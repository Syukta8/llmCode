# -*- coding: utf-8 -*-
"""
Interactive cross-platform installer, hardware & package scanner (`config/hardware.json`),
prerequisite verifier, source compiler for backend engines (llama.cpp, unsloth, strata, basalt, mlx),
venv-scoped CLI coding agent installer (opencode, claude, codex),
and full uninstaller (`--uninstall`) across Windows, Linux, and macOS.
"""
import getpass
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.paths import (
    BIN_DIR,
    CONFIG_DIR,
    HARDWARE_FILE,
    LOG_DIR,
    MODEL_DIR,
    SRC_DIR,
    get_basalt_binary,
    get_basalt_dir,
    get_executable_name,
    get_llama_server_binary,
    get_mlx_python,
    get_mlx_venv_dir,
    get_platform_name,
    get_strata_binary,
    get_strata_dir,
    get_strata_server_script,
    get_unsloth_cli,
    get_unsloth_python,
    get_unsloth_studio_dir,
    get_unsloth_venv_dir,
    is_apple_silicon,
    is_basalt_ada_gpu,
    is_basalt_supported,
    BASALT_SUPPORTED_COMPUTE_CAPS,
    is_unsloth_supported,
    load_hardware,
    parse_version_tuple,
    save_hardware,
    sync_config,
)
from src.common.process import stop_all_services
from src.common.ssl_utils import get_ssl_context


def _is_within_dir(target: Path, dest_resolved: Path) -> bool:
    """True when `target` stays inside `dest_resolved`, comparing realpath() strings.

    WHY: os.path.realpath normalizes '..' segments and resolves intermediate symlinks without
    requiring the path to exist yet, so dangling/relative links cannot slip past the containment
    check on any supported Python (3.10+), unlike is_relative_to() over an unresolved link or the
    tarfile filter='data' safe-extract API which only exists from 3.12 onward.
    """
    resolved = os.path.realpath(str(target))
    root = os.path.realpath(str(dest_resolved))
    return resolved == root or resolved.startswith(root + os.sep)


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    """Extracts a ZIP archive into dest_dir while blocking Zip Slip path traversal."""
    dest_resolved = Path(os.path.realpath(str(dest_dir)))
    with zipfile.ZipFile(archive_path, 'r') as zf:
        for member in zf.infolist():
            # ZIP carries no link/device semantics; containment alone decides acceptance.
            if not _is_within_dir(dest_resolved / member.filename, dest_resolved):
                raise ValueError(f"Unsafe ZIP member path blocked: {member.filename}")
        zf.extractall(dest_resolved)


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    """Extracts a tar.gz archive into dest_dir while blocking Tar Slip and device/FIFO/socket abuse."""
    dest_resolved = Path(os.path.realpath(str(dest_dir)))
    with tarfile.open(archive_path, 'r:gz') as tf:
        for member in tf.getmembers():
            # WHY first: links/devices must be rejected before extractall() can act on them, and a
            # link's own name is not the attack surface -- its target is (../../etc/passwd style).
            if member.issym() or member.islnk():
                link = Path(member.linkname)
                if link.is_absolute():
                    raise ValueError(f"Unsafe absolute TAR link target blocked: {member.name} -> {member.linkname}")
                # Hardlink targets in tar are relative to archive root; symlink targets are relative to member's parent dir.
                link_base = dest_resolved if member.islnk() else (dest_resolved / Path(member.name).parent)
                if not _is_within_dir(link_base / link, dest_resolved):
                    raise ValueError(f"Unsafe TAR link target blocked: {member.name} -> {member.linkname}")
            elif member.ischr() or member.isblk() or member.isfifo():
                raise ValueError(f"Unsafe TAR device/FIFO member blocked: {member.name}")
            if not _is_within_dir(dest_resolved / member.name, dest_resolved):
                raise ValueError(f"Unsafe TAR member path blocked: {member.name}")
        # Pre-validation above is the guard; filter='data' stays as defense-in-depth where present.
        if sys.version_info >= (3, 12):
            tf.extractall(dest_resolved, filter='data')
        else:
            tf.extractall(dest_resolved)


def _prompt_choice(prompt_text: str, valid_choices: List[str], default: str, non_interactive: bool = False) -> str:
    """Prompts user for a choice when running interactively, or returns default when non-interactive."""
    if non_interactive or not sys.stdin.isatty():
        return default
    while True:
        try:
            ans = input(f"{prompt_text} [{default}]: ").strip().lower()
        except EOFError:
            return default
        if not ans:
            return default
        if ans in valid_choices:
            return ans
        print(f"Please enter one of: {', '.join(valid_choices)}")


def find_windows_msvc(prefer_cuda_compat: bool = True) -> Optional[str]:
    """Locates vcvars64.bat on Windows via vswhere.exe.
    When prefer_cuda_compat is True, searches for Visual Studio 2022 (version [17.0,18.0))
    first, then Visual Studio 2019 (version [16.0,17.0)), to ensure compatibility with
    NVIDIA CUDA host compiler requirements before falling back to -latest.
    """
    if os.name != 'nt':
        return None
    vswhere = Path(os.environ.get('ProgramFiles(x86)', 'C:/Program Files (x86)')) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    if vswhere.is_file():
        if prefer_cuda_compat:
            for ver_range in ('[17.0,18.0)', '[16.0,17.0)'):
                try:
                    res = subprocess.run(
                        [str(vswhere), '-latest', '-version', ver_range, '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath'],
                        capture_output=True, text=True, timeout=5
                    )
                    lines = [ln.strip() for ln in (res.stdout or '').splitlines() if ln.strip()]
                    install_dir = lines[0] if lines else ''
                    if install_dir:
                        vcvars = Path(install_dir) / 'VC' / 'Auxiliary' / 'Build' / 'vcvars64.bat'
                        if vcvars.is_file():
                            return str(vcvars)
                except Exception:
                    pass
        try:
            res = subprocess.run(
                [str(vswhere), '-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath'],
                capture_output=True, text=True, timeout=5
            )
            lines = [ln.strip() for ln in (res.stdout or '').splitlines() if ln.strip()]
            install_dir = lines[0] if lines else ''
            if install_dir:
                vcvars = Path(install_dir) / 'VC' / 'Auxiliary' / 'Build' / 'vcvars64.bat'
                if vcvars.is_file():
                    return str(vcvars)
        except Exception:
            pass
    if shutil.which('cl.exe') or shutil.which('cl'):
        return 'PATH'
    return None


def check_c_compiler() -> Tuple[bool, str]:
    """Checks whether a C/C++ compiler is installed across Windows, Linux, and macOS."""
    plat = get_platform_name()
    if plat == 'windows':
        msvc = find_windows_msvc()
        if msvc:
            return True, f"MSVC ({msvc})"
        if shutil.which('g++') or shutil.which('clang++'):
            return True, shutil.which('g++') or shutil.which('clang++') or ''
        return False, "Missing MSVC Build Tools (cl.exe) or MinGW g++"
    else:
        for comp in ('g++', 'clang++', 'c++'):
            found = shutil.which(comp)
            if found:
                return True, found
        return False, "Missing C++ compiler (g++ / clang++)"


def _find_nvidia_smi() -> Optional[str]:
    """Locates nvidia-smi across PATH and standard Windows/Linux driver directories."""
    found = shutil.which('nvidia-smi')
    if found:
        return found
    if os.name == 'nt':
        win_candidates = [
            Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'nvidia-smi.exe',
            Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'NVIDIA Corporation' / 'NVSMI' / 'nvidia-smi.exe',
        ]
        for c in win_candidates:
            if c.is_file():
                return str(c)
        driver_store = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'DriverStore' / 'FileRepository'
        if driver_store.is_dir():
            for p in sorted(driver_store.glob('nv*/nvidia-smi.exe'), reverse=True):
                if p.is_file():
                    return str(p)
    else:
        for p_str in ('/usr/bin/nvidia-smi', '/usr/local/nvidia/bin/nvidia-smi', '/opt/cuda/bin/nvidia-smi'):
            if Path(p_str).is_file():
                return p_str
    return None


def _find_nvcc() -> Optional[str]:
    """Locates CUDA compiler (nvcc) across PATH, CUDA_PATH/CUDA_HOME, and Linux/Windows toolkit directories."""
    found = shutil.which('nvcc')
    if found:
        return found
    exe = get_executable_name('nvcc')
    for env_key in ('CUDA_PATH', 'CUDA_HOME'):
        env_val = os.environ.get(env_key, '').strip()
        if env_val:
            cand = Path(env_val) / 'bin' / exe
            if cand.is_file():
                return str(cand)
    if os.name == 'nt':
        cuda_base = Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'NVIDIA GPU Computing Toolkit' / 'CUDA'
        if cuda_base.is_dir():
            for p in sorted(cuda_base.glob(f'v*/bin/{exe}'), reverse=True):
                if p.is_file():
                    return str(p)
    else:
        for p_str in (
            '/usr/local/cuda/bin/nvcc',
            '/opt/cuda/bin/nvcc',
            '/usr/lib/nvidia-cuda-toolkit/bin/nvcc',
            '/usr/bin/nvcc',
        ):
            if Path(p_str).is_file():
                return p_str
        usr_local = Path('/usr/local')
        if usr_local.is_dir():
            for p in sorted(usr_local.glob('cuda-*/bin/nvcc'), reverse=True):
                if p.is_file():
                    return str(p)
    return None


def _detect_apple_silicon_p_cores() -> Optional[int]:
    """Queries macOS sysctl hw.perflevel0.physicalcpu for Apple Silicon Performance core count."""
    if get_platform_name() != 'macos':
        return None
    try:
        res = subprocess.run(
            ['sysctl', '-n', 'hw.perflevel0.physicalcpu'],
            capture_output=True, text=True, timeout=2
        )
        if res.returncode == 0 and res.stdout.strip().isdigit():
            val = int(res.stdout.strip())
            if val > 0:
                return val
    except Exception:
        pass
    return None


def _strip_macos_quarantine(target_path: Path) -> None:
    """Removes macOS Gatekeeper com.apple.quarantine attributes and sets 0o755 on binaries/dylibs."""
    if get_platform_name() != 'macos' or not target_path.exists():
        return
    try:
        subprocess.run(['xattr', '-cr', str(target_path)], capture_output=True, timeout=5)
    except Exception:
        pass
    try:
        if target_path.is_file():
            target_path.chmod(0o755)
        elif target_path.is_dir():
            for p in target_path.rglob('*'):
                if p.is_file() and (p.suffix in ('.dylib', '.so') or 'llama-' in p.name or p.name in ('koboldcpp', 'ollama', 'opencode')):
                    try:
                        p.chmod(0o755)
                    except Exception:
                        pass
    except Exception:
        pass


def _detect_windows_gpu_wmi() -> Optional[Dict[str, Any]]:
    """Queries Windows Win32_VideoController via PowerShell CIM as a fallback when nvidia-smi is unavailable."""
    if os.name != 'nt':
        return None
    ps_bin = shutil.which('powershell') or shutil.which('pwsh')
    if not ps_bin:
        return None
    try:
        cmd = [
            ps_bin, '-NoProfile', '-NonInteractive', '-Command',
            'Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress'
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=6)
        if res.returncode == 0 and res.stdout.strip():
            raw = json.loads(res.stdout.strip())
            controllers = raw if isinstance(raw, list) else [raw]
            for ctrl in controllers:
                if not isinstance(ctrl, dict):
                    continue
                name = str(ctrl.get('Name') or '').strip()
                if 'nvidia' in name.lower():
                    adapter_ram = int(ctrl.get('AdapterRAM') or 0)
                    vram_mb = adapter_ram // (1024 * 1024) if adapter_ram > 0 else 0
                    # WMI AdapterRAM is a 32-bit uint that caps at 4095 MB on >=4GB GPUs
                    if vram_mb <= 0 or vram_mb >= 4095:
                        vram_mb = max(vram_mb, 8192)
                    return {
                        'available': True,
                        'acceleration': 'cuda',
                        'name': name,
                        'vram_mb': vram_mb,
                        'count': 1,
                        'compute_capability': '',
                        'cuda_arch': '',
                        'driver_version': str(ctrl.get('DriverVersion') or '').strip(),
                    }
    except Exception:
        pass
    return None


def detect_gpu_acceleration() -> str:
    """
    Auto-detects available hardware acceleration:
    - 'cuda': NVIDIA GPU on Windows or Linux
    - 'metal': Apple Silicon / macOS
    - 'cpu': Fallback
    """
    plat = get_platform_name()
    if plat == 'macos':
        return 'metal'
    smi_bin = _find_nvidia_smi()
    nvcc_bin = _find_nvcc()
    if smi_bin or nvcc_bin:
        if smi_bin:
            try:
                res = subprocess.run([smi_bin, '-L'], capture_output=True, text=True, timeout=5)
                if res.returncode == 0 and 'GPU' in res.stdout:
                    return 'cuda'
            except Exception:
                pass
        if nvcc_bin:
            return 'cuda'
    if plat == 'windows' and _detect_windows_gpu_wmi():
        return 'cuda'
    return 'cpu'


def _detect_ram_mb() -> int:
    """Detects total system RAM in MB across Windows, macOS, and Linux."""
    try:
        if os.name == 'nt':
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('sullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys // (1024 * 1024))
        elif sys.platform == 'darwin':
            total_b = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True, timeout=2).strip())
            return total_b // (1024 * 1024)
        else:
            for line in Path('/proc/meminfo').read_text(encoding='utf-8').splitlines():
                if line.startswith('MemTotal:'):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 8192


def _detect_gpu_details() -> Dict[str, Any]:
    """Scans GPU name, VRAM, CUDA compute capability, and acceleration type."""
    plat = get_platform_name()
    accel = detect_gpu_acceleration()
    info: Dict[str, Any] = {
        'available': False,
        'acceleration': accel,
        'name': 'CPU Only',
        'vram_mb': 0,
        'count': 0,
        'compute_capability': '',
        'cuda_arch': '',
        'driver_version': '',
    }

    if plat == 'macos':
        ram_mb = _detect_ram_mb()
        name = 'Apple Metal GPU'
        try:
            res = subprocess.run(['system_profiler', 'SPDisplaysDataType'], capture_output=True, text=True, timeout=4)
            if res.returncode == 0:
                m = re.search(r'Chipset Model:\s*(.+)', res.stdout)
                if m:
                    name = m.group(1).strip()
        except Exception:
            pass
        info.update({
            'available': True,
            'acceleration': 'metal',
            'name': name,
            'vram_mb': int(ram_mb * 0.75),
            'count': 1,
        })
        return info

    smi_bin = _find_nvidia_smi()
    if smi_bin:
        try:
            res = subprocess.run(
                [smi_bin, '--query-gpu=name,memory.total,compute_cap,driver_version', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=5
            )
            has_cc_col = True
            if res.returncode != 0 or not res.stdout.strip():
                has_cc_col = False
                res = subprocess.run(
                    [smi_bin, '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits'],
                    capture_output=True, text=True, timeout=5
                )
            if res.returncode == 0 and res.stdout.strip():
                lines = [ln.strip() for ln in res.stdout.strip().splitlines() if ln.strip()]
                parts = [x.strip() for x in lines[0].split(',')]
                name = parts[0] if len(parts) > 0 and parts[0] else 'NVIDIA GPU'
                vram = 0
                if len(parts) > 1:
                    m_vram = re.search(r'(\d+(?:\.\d+)?)', parts[1])
                    if m_vram:
                        vram = int(float(m_vram.group(1)))
                if has_cc_col:
                    raw_cc = parts[2] if len(parts) > 2 else ''
                    drv = parts[3] if len(parts) > 3 else ''
                else:
                    raw_cc = ''
                    drv = parts[2] if len(parts) > 2 else ''
                cc = raw_cc if re.match(r'^\d+\.\d+$', raw_cc) else ''
                cuda_arch = cc.replace('.', '') if cc else ''
                info.update({
                    'available': True,
                    'acceleration': 'cuda',
                    'name': name,
                    'vram_mb': vram if vram > 0 else 8192,
                    'count': len(lines),
                    'compute_capability': cc,
                    'cuda_arch': cuda_arch,
                    'driver_version': drv,
                })
                return info
        except Exception:
            pass

    if plat == 'windows':
        wmi_gpu = _detect_windows_gpu_wmi()
        if wmi_gpu:
            info.update(wmi_gpu)
            return info
    return info


def scan_and_save_hardware() -> Dict[str, Any]:
    """
    Scans system CPU, RAM, GPU, and installed build packages, computes optimal
    compilation flags and runtime defaults for llama.cpp, koboldcpp, and ollama,
    and writes the profile to `config/hardware.json`.
    """
    plat = get_platform_name()
    cpu_cores = os.cpu_count() or 4
    p_cores = _detect_apple_silicon_p_cores() if plat == 'macos' else None
    ram_mb = _detect_ram_mb()
    gpu = _detect_gpu_details()
    has_cc, cc_detail = check_c_compiler()
    nvcc_path = _find_nvcc()

    packages = {
        'git': {'installed': bool(shutil.which('git')), 'path': shutil.which('git')},
        'c_compiler': {'installed': has_cc, 'detail': cc_detail},
        'cmake': {'installed': bool(shutil.which('cmake')), 'path': shutil.which('cmake')},
        'ninja': {'installed': bool(shutil.which('ninja')), 'path': shutil.which('ninja')},
        'make': {'installed': bool(shutil.which('make')), 'path': shutil.which('make')},
        'go': {'installed': bool(shutil.which('go')), 'path': shutil.which('go')},
        'nvcc': {'installed': bool(nvcc_path), 'path': nvcc_path},
        'npm': {'installed': bool(shutil.which('npm')), 'path': shutil.which('npm')},
        'curl': {'installed': bool(shutil.which('curl')), 'path': shutil.which('curl')},
    }

    # Auto-tune runtime settings based on detected VRAM / RAM & CPU cores (using P-cores on Apple Silicon)
    vram_mb = gpu.get('vram_mb', 0)
    if p_cores:
        opt_threads = max(2, min(32, p_cores))
    else:
        opt_threads = max(2, min(32, cpu_cores // 2 if cpu_cores >= 8 else max(2, cpu_cores - 1)))
    opt_threads_batch = max(opt_threads, min(64, cpu_cores - 2 if cpu_cores >= 8 else cpu_cores))

    if gpu['available']:
        if vram_mb >= 20000:      # 24GB+ (e.g. RTX 3090/4090/5090 or 32GB+ Mac)
            opt_layers = 99
            opt_context = 32768
            opt_parallel = 4
            opt_batch = 4096
            opt_ubatch = 512
        elif vram_mb >= 11000:    # 12GB - 16GB
            opt_layers = 48
            opt_context = 16384
            opt_parallel = 2
            opt_batch = 2048
            opt_ubatch = 512
        elif vram_mb >= 7000:     # 8GB
            opt_layers = 32
            opt_context = 16384
            opt_parallel = 2
            opt_batch = 2048
            opt_ubatch = 256
        else:                     # <= 6GB (e.g. 3GB - 4GB GTX 1050)
            opt_layers = 8
            opt_context = 8192
            opt_parallel = 1
            opt_batch = 2048
            opt_ubatch = 256
        opt_flash_attn = 'on'
    else:
        opt_layers = 0
        opt_context = 8192 if ram_mb >= 16000 else 4096
        opt_parallel = 1
        opt_batch = 1024
        opt_ubatch = 256
        opt_flash_attn = 'off'

    # Auto-tune build flags for llama.cpp, koboldcpp, and ollama
    parallel_jobs = max(2, min(16, cpu_cores - 1 if cpu_cores > 2 else 2))
    is_msvc = (plat == 'windows' and cc_detail.startswith('MSVC'))
    llama_cmake_flags = [
        '-DCMAKE_BUILD_TYPE=Release',
        '-DGGML_NATIVE=ON',
    ]
    if not is_msvc:
        # GCC/Clang Release flags; MSVC receives /O2 from Release and SIMD from GGML_NATIVE=ON.
        llama_cmake_flags.extend([
            '-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG -march=native -mtune=native',
            '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -march=native -mtune=native',
        ])
    if gpu['acceleration'] == 'cuda' and nvcc_path:
        llama_cmake_flags.extend([
            '-DGGML_CUDA=ON',
            f'-DCMAKE_CUDA_COMPILER={nvcc_path}',
            '-DGGML_CUDA_FA_ALL_QUANTS=ON',
        ])
        if not is_msvc:
            # Global CMAKE_CUDA_FLAGS (-O3) breaks MSVC CMake TryCompile Debug (/RTC1 vs /O2 D8016);
            # ggml-cuda already applies -use_fast_math and Release applies /O2.
            llama_cmake_flags.append('-DCMAKE_CUDA_FLAGS_RELEASE=-O3 -DNDEBUG -use_fast_math')
        cc_str = gpu.get('compute_capability', '')
        try:
            cc_float = float(cc_str)
        except (ValueError, TypeError):
            cc_float = 0.0
        # Pascal / GTX 1000 (< 7.0) lacks Tensor Cores: force MMQ with DP4A integer instructions
        if 0 < cc_float < 7.0:
            llama_cmake_flags.append('-DGGML_CUDA_FORCE_MMQ=ON')
        # Turing / Ampere / Ada / Blackwell (>= 7.0): omit FORCE_MMQ so cuBLAS utilizes native Tensor Cores

        if gpu.get('cuda_arch'):
            llama_cmake_flags.append(f"-DCMAKE_CUDA_ARCHITECTURES={gpu['cuda_arch']}")
    elif gpu['acceleration'] == 'metal':
        llama_cmake_flags.append('-DGGML_METAL=ON')

    kobold_make_flags = ['LLAMA_PORTABLE=1']
    if gpu['acceleration'] == 'cuda' and nvcc_path:
        kobold_make_flags.append('LLAMA_CUBLAS=1')

    hw_data = {
        'platform': plat,
        'arch': platform.machine(),
        'cpu': {
            'logical_cores': cpu_cores,
            'recommended_threads': opt_threads,
        },
        'ram': {
            'total_mb': ram_mb,
            'total_gb': round(ram_mb / 1024, 1),
        },
        'gpu': gpu,
        'packages': packages,
        'build_config': {
            'parallel_jobs': parallel_jobs,
            'llama_cpp_cmake_flags': llama_cmake_flags,
            'koboldcpp_make_flags': kobold_make_flags,
        },
        'runtime_defaults': {
            'layers': opt_layers,
            'context': opt_context,
            'parallel': opt_parallel,
            'threads': opt_threads,
            'threads_batch': opt_threads_batch,
            'batch': opt_batch,
            'ubatch': opt_ubatch,
            'flash_attn': opt_flash_attn,
            'kv_cache': 'q8_0',
        },
    }

    save_hardware(hw_data)
    return hw_data


def print_hardware_and_package_report(hw: Dict[str, Any]):
    """Displays the upfront hardware and package scan report to the user."""
    gpu = hw['gpu']
    print("\n=== Hardware & Package Scan (Saved to config/hardware.json) ===")
    print(f"  OS / Arch  : {hw['platform'].upper()} ({hw['arch']})")
    print(f"  CPU Cores  : {hw['cpu']['logical_cores']} logical (auto-tuned threads: {hw['runtime_defaults']['threads']})")
    print(f"  System RAM : {hw['ram']['total_gb']} GB ({hw['ram']['total_mb']} MB)")
    if gpu['available']:
        cc_str = f" | Compute {gpu['compute_capability']}" if gpu.get('compute_capability') else ""
        print(f"  GPU        : {gpu['name']} ({gpu['vram_mb']} MB VRAM | {gpu['acceleration'].upper()}{cc_str})")
    else:
        print("  GPU        : None detected (CPU mode)")
    print(f"  Auto-Tuned : layers={hw['runtime_defaults']['layers']}, ctx={hw['runtime_defaults']['context']}, batch={hw['runtime_defaults']['batch']}")

    print("\n--- Detected System Packages ---")
    for pkg_name, pkg_info in hw['packages'].items():
        status = "INSTALLED" if pkg_info['installed'] else "MISSING  "
        detail = pkg_info.get('path') or pkg_info.get('detail') or 'Not found'
        print(f"  [{status}] {pkg_name:14s} : {detail}")


def _pkg_install_cmd(plat: str, tool: str) -> List[str]:
    """Returns automated package manager install command for a given platform and tool."""
    if plat == 'windows':
        mapping = {
            'git': ['winget', 'install', '--id', 'Git.Git', '-e', '--source', 'winget'],
            'cmake': ['winget', 'install', '--id', 'Kitware.CMake', '-e', '--source', 'winget'],
            'ninja': ['winget', 'install', '--id', 'Ninja-build.Ninja', '-e', '--source', 'winget'],
            'compiler': [
                'winget', 'install', '--id', 'Microsoft.VisualStudio.2022.BuildTools',
                '--override', '--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive'
            ],
            'go': ['winget', 'install', '--id', 'GoLang.Go', '-e', '--source', 'winget'],
            'cuda': ['winget', 'install', '--id', 'Nvidia.CUDA', '-e', '--source', 'winget'],
            'nodejs': ['winget', 'install', '--id', 'OpenJS.NodeJS.LTS', '-e', '--source', 'winget'],
        }
        return mapping.get(tool, [])

    elif plat == 'macos':
        if tool in ('compiler', 'make'):
            return ['xcode-select', '--install']
        mapping = {
            'git': ['brew', 'install', 'git'],
            'cmake': ['brew', 'install', 'cmake'],
            'ninja': ['brew', 'install', 'ninja'],
            'go': ['brew', 'install', 'go'],
            'nodejs': ['brew', 'install', 'node'],
        }
        return mapping.get(tool, [])

    else:  # linux
        if shutil.which('apt-get'):
            pkg_map = {
                'git': 'git',
                'compiler': 'build-essential',
                'cmake': 'cmake',
                'ninja': 'ninja-build',
                'make': 'make',
                'go': 'golang-go',
                'cuda': 'nvidia-cuda-toolkit',
                'nodejs': 'nodejs npm',
            }
            pkg = pkg_map.get(tool)
            if not pkg:
                return []
            pkgs = pkg.split()
            return ['sudo', 'apt-get', 'install', '-y'] + pkgs
        elif shutil.which('dnf'):
            pkg_map = {
                'git': 'git',
                'compiler': 'gcc-c++',
                'cmake': 'cmake',
                'ninja': 'ninja-build',
                'make': 'make',
                'go': 'golang',
                'cuda': 'cuda-toolkit',
                'nodejs': 'nodejs npm',
            }
            pkg = pkg_map.get(tool)
            if not pkg:
                return []
            pkgs = pkg.split()
            return ['sudo', 'dnf', 'install', '-y'] + pkgs
        elif shutil.which('pacman'):
            pkg_map = {
                'git': 'git',
                'compiler': 'base-devel',
                'cmake': 'cmake',
                'ninja': 'ninja',
                'make': 'make',
                'go': 'go',
                'cuda': 'cuda',
                'nodejs': 'nodejs npm',
            }
            pkg = pkg_map.get(tool)
            if not pkg:
                return []
            pkgs = pkg.split()
            return ['sudo', 'pacman', '-S', '--noconfirm'] + pkgs
        return []


def _manual_guide(plat: str, tool: str) -> str:
    """Returns human-readable manual installation instructions when user declines auto-install."""
    cmd = _pkg_install_cmd(plat, tool)
    if cmd:
        return f"Run manually: {' '.join(cmd)}"
    if plat == 'windows':
        return f"Install {tool} via https://winget.run or official installer and add to PATH."
    if plat == 'macos':
        return f"Install Homebrew (https://brew.sh) then run: brew install {tool}"
    return f"Install {tool} using your Linux distribution's package manager."


def inspect_requirements(
    needs_llama_src: bool,
    needs_unsloth_src: bool = False,
    needs_strata_src: bool = False,
    needs_basalt_src: bool = False,
    accel: str = 'cpu',
) -> List[Dict]:
    """
    Inspects system for required build tools based on selected engines to compile/install.
    Returns a list of requirement dicts: {name, found, detail, install_cmd, manual_guide}.
    """
    plat = get_platform_name()
    reqs = []

    if not (needs_llama_src or needs_unsloth_src or needs_strata_src or needs_basalt_src):
        return reqs

    git_bin = shutil.which('git')
    reqs.append({
        'name': 'git',
        'found': bool(git_bin),
        'detail': git_bin or 'Not found in PATH',
        'install_cmd': _pkg_install_cmd(plat, 'git'),
        'manual_guide': _manual_guide(plat, 'git'),
    })

    if needs_llama_src or needs_strata_src or needs_basalt_src:
        has_cc, cc_detail = check_c_compiler()
        reqs.append({
            'name': 'c++ compiler',
            'found': has_cc,
            'detail': cc_detail,
            'install_cmd': _pkg_install_cmd(plat, 'compiler'),
            'manual_guide': _manual_guide(plat, 'compiler'),
        })

        cmake_bin = shutil.which('cmake')
        reqs.append({
            'name': 'cmake',
            'found': bool(cmake_bin),
            'detail': cmake_bin or 'Not found in PATH',
            'install_cmd': _pkg_install_cmd(plat, 'cmake'),
            'manual_guide': _manual_guide(plat, 'cmake'),
        })
        ninja_bin = shutil.which('ninja') or shutil.which('make')
        reqs.append({
            'name': 'ninja / make',
            'found': bool(ninja_bin),
            'detail': ninja_bin or 'Not found in PATH',
            'install_cmd': _pkg_install_cmd(plat, 'ninja'),
            'manual_guide': _manual_guide(plat, 'ninja'),
        })

    if accel == 'cuda' and (needs_llama_src or needs_strata_src or needs_basalt_src):
        nvcc_bin = _find_nvcc()
        reqs.append({
            'name': 'cuda-toolkit (nvcc)',
            'found': bool(nvcc_bin),
            'detail': str(nvcc_bin) if nvcc_bin else 'NVIDIA GPU found, but nvcc compiler missing (will fallback to CPU if not installed)',
            'install_cmd': _pkg_install_cmd(plat, 'cuda'),
            'manual_guide': _manual_guide(plat, 'cuda'),
            'optional': not needs_basalt_src,
        })

    return reqs


def verify_and_install_requirements(reqs: List[Dict], non_interactive: bool = False) -> bool:
    """
    Displays requirement check results. If any required tool is missing, asks user
    permission to auto-install. If declined, prints manual installation guidance.
    """
    if not reqs:
        return True

    print("\n--- Build Requirements Verification ---")
    missing = []
    for r in reqs:
        status = "FOUND" if r['found'] else ("OPTIONAL-MISSING" if r.get('optional') else "MISSING")
        print(f"  [{status}] {r['name']:20s} : {r['detail']}")
        if not r['found']:
            missing.append(r)

    if not missing:
        print("All build requirements satisfied.\n")
        return True

    print("\nMissing requirements detected:")
    for m in missing:
        print(f"  - {m['name']}: {m['manual_guide']}")

    ans = _prompt_choice(
        "\nPermit auto-install of missing requirements now? (y/n)",
        ['y', 'yes', 'n', 'no'],
        default='n',
        non_interactive=non_interactive,
    )

    if ans in ('y', 'yes'):
        for m in missing:
            cmd = m.get('install_cmd')
            if cmd:
                print(f"Installing {m['name']} -> {' '.join(cmd)}")
                try:
                    subprocess.run(cmd, check=True)
                except Exception as e:
                    print(f"Warning: Auto-install failed for {m['name']}: {e}")
                    print(f"Guidance: {m['manual_guide']}")
        # Re-scan hardware.json after package installation
        scan_and_save_hardware()
        mandatory_ok = True
        for m in missing:
            if not m.get('optional'):
                if m['name'] == 'c++ compiler':
                    ok, _ = check_c_compiler()
                elif m['name'] == 'ninja / make':
                    ok = bool(shutil.which('ninja') or shutil.which('make'))
                elif m['name'] == 'golang (go)':
                    ok = bool(shutil.which('go'))
                else:
                    ok = bool(shutil.which(m['name'].split()[0]))
                if not ok:
                    mandatory_ok = False
        return mandatory_ok
    else:
        print("\n=== Manual Installation Guidance ===")
        for m in missing:
            print(f"  * {m['name']}: {m['manual_guide']}")
        print("After installing the tools above, re-run setup or choose prebuilt binaries.\n")
        mandatory_missing = [m for m in missing if not m.get('optional')]
        return len(mandatory_missing) == 0


def _compute_sha256(path: Path) -> str:
    """Hashes a file in 1 MiB chunks so multi-GB release archives never need to fit in memory."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_sha256(dest: Path) -> str:
    """Reads the expected digest from a sibling sha256sum.txt / <name>.sha256 sidecar, else ''.

    WHY: release archives ship checksums next to the binaries; matching them locally (no extra
    network fetch) catches truncated or tampered downloads before anything is extracted into bin/.
    """
    for sidecar in (dest.with_name('sha256sum.txt'), Path(str(dest) + '.sha256')):
        if not sidecar.is_file():
            continue
        hashes = []
        try:
            lines = sidecar.read_text(encoding='utf-8', errors='replace').splitlines()
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if parts and len(parts[0]) == 64 and all(c in '0123456789abcdefABCDEF' for c in parts[0]):
                hashes.append((parts[0].lower(), Path(parts[-1]).name if len(parts) > 1 else ''))
        named = next((h for h, n in hashes if n == dest.name), None)
        if named:
            return named
        # Bare sidecar (single digest, no filename column) still pairs with the download beside it.
        if len(hashes) == 1:
            return hashes[0][0]
    return ''


def download_file(url: str, dest: Path, expected_sha256: str = '') -> Path:
    """Downloads a URL to dest atomically (via .part + os.replace), verifying checksums when present."""
    print(f"Downloading {url} ...")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + '.part')
    req = urllib.request.Request(url, headers={'User-Agent': 'llmCode-Installer/1.0'})
    try:
        # WHY .part then replace: an interrupted download must never leave a half-written archive
        # sitting at the final path where callers would treat it as complete and extract it.
        with urllib.request.urlopen(req, timeout=60, context=get_ssl_context()) as resp, open(part_path, 'wb') as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        raw_exp = (expected_sha256 or '').strip().lower()
        if raw_exp.startswith('sha256:'):
            raw_exp = raw_exp[len('sha256:'):].strip()
        expected = raw_exp if (len(raw_exp) == 64 and all(c in '0123456789abcdef' for c in raw_exp)) else _expected_sha256(dest)
        actual = _compute_sha256(part_path)
        if expected and expected != actual:
            raise ValueError(f"SHA-256 mismatch for {dest.name}: expected {expected}, got {actual}")
        os.replace(part_path, dest)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise
    print(f"Saved to {dest}")
    return dest


# ==============================================================================
# Engine 1: llama.cpp (Hardware-Tuned via config/hardware.json)
# ==============================================================================
def _filter_cmake_flags_for_msvc(flags: List[str]) -> List[str]:
    """Strip GCC/global-CUDA flags that collide with MSVC (D8016 /RTC1 vs /O2, D9002)."""
    filtered: List[str] = []
    for flag in flags:
        if flag.startswith(('-DCMAKE_C_FLAGS=', '-DCMAKE_CXX_FLAGS=')) and (
            '-O3' in flag or '-march=' in flag or '-mtune=' in flag
        ):
            continue
        if flag.startswith('-DCMAKE_CUDA_FLAGS=') and '-O3' in flag:
            continue
        filtered.append(flag)
    return filtered


def compile_llama_cpp(accel: str) -> bool:
    """Clones and compiles llama.cpp inside src/llama.cpp using flags from config/hardware.json."""
    hw = load_hardware() or scan_and_save_hardware()
    src_dir = SRC_DIR / 'llama.cpp'
    if not (src_dir / 'CMakeLists.txt').is_file():
        print(f"Cloning llama.cpp into {src_dir} ...")
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/ggml-org/llama.cpp.git', str(src_dir)], check=True)

    cmake_flags = list(hw.get('build_config', {}).get('llama_cpp_cmake_flags', ['-DCMAKE_BUILD_TYPE=Release']))
    msvc = find_windows_msvc() if os.name == 'nt' else None
    if msvc:
        cmake_flags = _filter_cmake_flags_for_msvc(cmake_flags)
    use_cuda = any('GGML_CUDA=ON' in f for f in cmake_flags)
    use_metal = any('GGML_METAL=ON' in f for f in cmake_flags)

    build_subdir = 'build-cuda' if use_cuda else ('build-metal' if use_metal else 'build')
    build_dir = src_dir / build_subdir

    target_bin = build_dir / 'bin' / get_executable_name('llama-server')
    if not target_bin.is_file() and (build_dir / 'CMakeCache.txt').is_file():
        shutil.rmtree(build_dir, ignore_errors=True)

    cmake_args = ['cmake', '-S', str(src_dir), '-B', str(build_dir)]
    if shutil.which('ninja'):
        cmake_args.extend(['-G', 'Ninja'])
    cmake_args.extend(cmake_flags)

    jobs = str(hw.get('build_config', {}).get('parallel_jobs', 4))
    build_cmd = ['cmake', '--build', str(build_dir), '--config', 'Release', '--target', 'llama-server', '-j', jobs]

    print(f"Compiling llama.cpp with hardware flags: {' '.join(cmake_flags)} (-j {jobs})")
    env = dict(os.environ)
    nvcc_bin = _find_nvcc()
    if nvcc_bin:
        nvcc_dir = str(Path(nvcc_bin).parent)
        env['PATH'] = nvcc_dir + os.pathsep + env.get('PATH', '')
    try:
        if os.name == 'nt':
            if msvc and msvc != 'PATH':
                cfg_line = f'call "{msvc}" && ' + ' '.join(f'"{a}"' if ' ' in a else a for a in cmake_args)
                bld_line = f'call "{msvc}" && ' + ' '.join(f'"{a}"' if ' ' in a else a for a in build_cmd)
                subprocess.run(cfg_line, shell=True, check=True, env=env)
                subprocess.run(bld_line, shell=True, check=True, env=env)
            else:
                subprocess.run(cmake_args, check=True, env=env)
                subprocess.run(build_cmd, check=True, env=env)
        else:
            subprocess.run(cmake_args, check=True, env=env)
            subprocess.run(build_cmd, check=True, env=env)
        print(f"llama.cpp compiled successfully in {build_dir}")
        return True
    except Exception as e:
        print(f"Error compiling llama.cpp: {e}")
        return False


_FALLBACK_LLAMA_TAG = 'b12304'


def _detect_local_cuda_version() -> Optional[Tuple[int, int]]:
    """Parses installed nvcc major/minor version when available."""
    nvcc_bin = _find_nvcc()
    if not nvcc_bin:
        return None
    try:
        res = subprocess.run([nvcc_bin, '--version'], capture_output=True, text=True, timeout=5)
        m = re.search(r'release\s+(\d+)\.(\d+)', res.stdout or '')
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return None


def _preferred_cuda_tag(hw: Optional[Dict[str, Any]] = None) -> str:
    """Chooses compatible prebuilt CUDA flavor ('12.4' or '13.5') from GPU arch and local CUDA.
    Pascal/GTX 1000 (< 7.5) requires CUDA 12.4 because CUDA 13.x dropped sm_61.
    """
    hw_data = hw if hw is not None else load_hardware()
    cc_str = (hw_data or {}).get('gpu', {}).get('compute_capability', '')
    try:
        cc_float = float(cc_str)
    except (ValueError, TypeError):
        cc_float = 0.0
    if 0 < cc_float < 7.5:
        return '12.4'
    local_cuda = _detect_local_cuda_version()
    if local_cuda and local_cuda[0] >= 13:
        return '13.5'
    return '12.4'


def _extract_asset_cuda_ver(name_lower: str) -> str:
    m = re.search(r'(?:cuda|cu)[-_]?(\d+\.\d+)', name_lower)
    return m.group(1) if m else ''


def _select_llama_release_assets(
    assets: List[Dict[str, Any]],
    plat: str,
    machine: str,
    accel: str,
    prefer_cuda_ver: str = '12.4',
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Selects (target_asset, cudart_asset) from GitHub release assets for platform/arch/accel."""
    is_arm64 = machine.lower() in ('arm64', 'aarch64')
    target_arch = 'arm64' if is_arm64 else 'x64'

    def _matches_arch(name: str) -> bool:
        if target_arch == 'arm64':
            return 'arm64' in name or 'aarch64' in name
        return ('x64' in name or 'amd64' in name) and 'arm64' not in name and 'aarch64' not in name

    if plat == 'windows':
        win_assets = [
            a for a in assets
            if ('bin-win' in a.get('name', '').lower() or '-win' in a.get('name', '').lower())
            and _matches_arch(a.get('name', '').lower())
        ]
        if accel == 'cuda':
            cuda_bins = [
                a for a in win_assets
                if not a['name'].lower().startswith('cudart-')
                and ('cuda' in a['name'].lower() or 'cu12' in a['name'].lower() or 'cu11' in a['name'].lower())
            ]
            cudarts = [
                a for a in win_assets
                if a['name'].lower().startswith('cudart-')
                and ('cuda' in a['name'].lower() or 'cu12' in a['name'].lower() or 'cu11' in a['name'].lower())
            ]
            target_asset = next(
                (a for a in cuda_bins if _extract_asset_cuda_ver(a['name'].lower()) == prefer_cuda_ver),
                cuda_bins[0] if cuda_bins else None,
            )
            chosen_ver = _extract_asset_cuda_ver(target_asset['name'].lower()) if target_asset else prefer_cuda_ver
            cudart_asset = next(
                (a for a in cudarts if _extract_asset_cuda_ver(a['name'].lower()) == chosen_ver),
                cudarts[0] if cudarts else None,
            )
            return target_asset, cudart_asset

        non_cuda = [
            a for a in win_assets
            if not a['name'].lower().startswith('cudart-')
            and not any(tag in a['name'].lower() for tag in ('cuda', 'cu12', 'cu11', 'rocm', 'sycl', 'opencl', 'openvino'))
        ]
        for pref in ('cpu', 'avx2', 'vulkan'):
            hit = next((a for a in non_cuda if pref in a['name'].lower()), None)
            if hit:
                return hit, None
        return (non_cuda[0] if non_cuda else None), None

    if plat == 'macos':
        mac_assets = [
            a for a in assets
            if ('bin-macos' in a.get('name', '').lower() or '-macos' in a.get('name', '').lower() or '-darwin' in a.get('name', '').lower())
            and 'xcframework' not in a.get('name', '').lower()
            and _matches_arch(a.get('name', '').lower())
        ]
        return (mac_assets[0] if mac_assets else None), None

    # Linux
    linux_assets = [
        a for a in assets
        if ('bin-ubuntu' in a.get('name', '').lower() or 'bin-linux' in a.get('name', '').lower() or '-linux' in a.get('name', '').lower())
        and _matches_arch(a.get('name', '').lower())
        and not any(skip in a.get('name', '').lower() for skip in ('s390x', 'snapdragon', 'rocm', 'sycl', 'openvino'))
    ]
    linux_bins = [a for a in linux_assets if not a['name'].lower().startswith('cudart-')]
    if accel == 'cuda':
        cuda_bins = [a for a in linux_bins if 'cuda' in a['name'].lower()]
        target_asset = next(
            (a for a in cuda_bins if _extract_asset_cuda_ver(a['name'].lower()).startswith(prefer_cuda_ver.split('.')[0])),
            cuda_bins[0] if cuda_bins else None,
        )
        if not target_asset:
            target_asset = next((a for a in linux_bins if 'vulkan' in a['name'].lower()), None)
        if target_asset:
            chosen_ver = _extract_asset_cuda_ver(target_asset['name'].lower())
            cudart_asset = next(
                (a for a in linux_assets if a['name'].lower().startswith('cudart-') and (not chosen_ver or _extract_asset_cuda_ver(a['name'].lower()) == chosen_ver)),
                None,
            )
            return target_asset, cudart_asset
    cpu_bins = [a for a in linux_bins if 'cuda' not in a['name'].lower() and 'vulkan' not in a['name'].lower()]
    if cpu_bins:
        return cpu_bins[0], None
    return (linux_bins[0] if linux_bins else None), None


def _fetch_llama_release_assets() -> List[Dict[str, Any]]:
    """Fetches assets from the newest non-draft llama.cpp GitHub release that contains binary archives.
    Avoids metadata-only tags (such as v0.9.0 /releases/latest with only nightly-tag.txt).
    """
    headers = {'User-Agent': 'llmCode-Installer/1.0'}
    try:
        req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10", headers=headers)
        with urllib.request.urlopen(req, timeout=15, context=get_ssl_context()) as r:
            releases = json.loads(r.read())
        for rel in releases:
            if rel.get('draft'):
                continue
            assets = rel.get('assets', [])
            if any('bin-' in a.get('name', '').lower() for a in assets):
                return assets
    except Exception as e:
        print(f"Warning: Could not query llama.cpp GitHub releases API: {e}")

    try:
        req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest", headers=headers)
        with urllib.request.urlopen(req, timeout=15, context=get_ssl_context()) as r:
            return json.loads(r.read()).get('assets', [])
    except Exception:
        return []


def download_prebuilt_llama_cpp(accel: str) -> bool:
    """Downloads official prebuilt llama.cpp release archive from GitHub for Windows, macOS, or Linux.
    On Windows with CUDA, downloads BOTH the llama CUDA binary archive AND the mandatory
    cudart-llama companion archive so cublas64/cudart64 DLLs are present alongside llama-server.exe.
    On Linux, prefers CUDA/Vulkan prebuilt archives when accel == 'cuda', falling back to standard x64.
    On macOS, strips Gatekeeper com.apple.quarantine attributes after extraction.
    """
    plat = get_platform_name()
    dest_dir = BIN_DIR / plat
    dest_dir.mkdir(parents=True, exist_ok=True)

    assets = _fetch_llama_release_assets()
    prefer_cuda_ver = _preferred_cuda_tag()
    target_asset, cudart_asset = _select_llama_release_assets(
        assets, plat, platform.machine(), accel, prefer_cuda_ver=prefer_cuda_ver
    )

    if not target_asset:
        # Fallback to pinned known release tag URLs (avoiding /releases/latest which may be metadata-only)
        tag = _FALLBACK_LLAMA_TAG
        is_arm64 = platform.machine().lower() in ('arm64', 'aarch64')
        if plat == 'windows':
            arch_str = 'arm64' if is_arm64 else 'x64'
            if accel == 'cuda':
                asset_name = f"llama-{tag}-bin-win-cuda-{prefer_cuda_ver}-{arch_str}.zip"
            else:
                asset_name = f"llama-{tag}-bin-win-cpu-{arch_str}.zip"
        elif plat == 'macos':
            asset_name = f"llama-{tag}-bin-macos-{'arm64' if is_arm64 else 'x64'}.tar.gz"
        else:
            arch_str = 'arm64' if is_arm64 else 'x64'
            asset_name = f"llama-{tag}-bin-ubuntu-{arch_str}.tar.gz"
        target_asset = {
            'name': asset_name,
            'browser_download_url': f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{asset_name}"
        }

    if plat == 'windows' and accel == 'cuda' and not cudart_asset:
        arch_str = 'arm64' if platform.machine().lower() in ('arm64', 'aarch64') else 'x64'
        chosen_ver = _extract_asset_cuda_ver(target_asset['name'].lower()) or prefer_cuda_ver
        cudart_name = f"cudart-llama-bin-win-cuda-{chosen_ver}-{arch_str}.zip"
        cudart_asset = {
            'name': cudart_name,
            'browser_download_url': f"https://github.com/ggml-org/llama.cpp/releases/download/{_FALLBACK_LLAMA_TAG}/{cudart_name}"
        }

    def _download_and_extract(asset_obj: Dict[str, Any], stage_dir: Path) -> bool:
        archive_path = stage_dir / asset_obj['name']
        try:
            download_file(asset_obj['browser_download_url'], archive_path, expected_sha256=asset_obj.get('digest', ''))
        except Exception as e:
            print(f"Failed to download {asset_obj['browser_download_url']}: {e}")
            return False
        try:
            if archive_path.name.endswith('.zip'):
                _safe_extract_zip(archive_path, stage_dir)
            elif archive_path.name.endswith(('.tar.gz', '.tgz')):
                _safe_extract_tar(archive_path, stage_dir)
            return True
        finally:
            archive_path.unlink(missing_ok=True)

    # Copy allow-lists only: llama/ggml runtime artifacts from the main archive plus every CUDA DLL
    # shipped by the cudart companion (libcudart/libcublas on Linux). Unrelated co-located files are
    # never overwritten, and nothing lands in dest_dir until BOTH archives extracted cleanly.
    target_patterns = ('llama*', 'ggml*.dll', 'ggml*.so*', 'ggml*.dylib')
    cudart_patterns = ('cublas*.dll', 'cudart*.dll', '*.dll', 'libcudart*', 'libcublas*')

    # Stage OUTSIDE bin/<plat>/ so a failed download or traversal reject can never clobber the live
    # engine dir; unrelated co-located files (koboldcpp.exe, ollama.exe, user data) survive. Created
    # here rather than at entry so every path that can fail is covered by the finally cleanup below.
    stage_root = Path(tempfile.mkdtemp(prefix='llmcode_llama_'))

    try:
        # Phase 1: stage BOTH archives and collect only allow-listed files. Nothing touches dest_dir yet,
        # so a download or traversal-reject failure leaves the live engine directory exactly as found.
        staged_files: List[Path] = []

        if cudart_asset:
            print(f"Downloading companion CUDA runtime DLLs ({cudart_asset['name']})...")
            stage_dir = Path(tempfile.mkdtemp(prefix='llmcode_cudart_', dir=str(stage_root)))
            if not _download_and_extract(cudart_asset, stage_dir):
                return False
            for pattern in cudart_patterns:
                for staged in stage_dir.rglob(pattern):
                    if staged.is_file() and not staged.is_symlink() and staged not in staged_files:
                        staged_files.append(staged)

        stage_dir = Path(tempfile.mkdtemp(prefix='llmcode_llama_', dir=str(stage_root)))
        if not _download_and_extract(target_asset, stage_dir):
            return False
        for pattern in target_patterns:
            for staged in stage_dir.rglob(pattern):
                if staged.is_file() and not staged.is_symlink() and staged not in staged_files:
                    staged_files.append(staged)

        # Phase 2: clear ONLY stale llama/ggml/cuda runtime artifacts, preserving co-located koboldcpp/ollama DLLs.
        stale_patterns = (
            'llama*', 'ggml*.dll', 'ggml*.so*', 'ggml*.dylib',
            'cudart*.dll', 'cublas*.dll', 'mtmd*.dll', 'rpc*.dll',
            'libllama*.so*', 'libllama*.dylib', 'libggml*.so*', 'libggml*.dylib',
            'libcudart*', 'libcublas*',
        )
        for pat in stale_patterns:
            for stale in dest_dir.glob(pat):
                if stale.is_file() or stale.is_symlink():
                    stale.unlink(missing_ok=True)

        for staged in staged_files:
            shutil.copy2(staged, dest_dir / staged.name)

        if os.name != 'nt':
            for pattern in ('llama-*', '*.so*', '*.dylib'):
                for p in dest_dir.rglob(pattern):
                    if p.is_file() and not p.is_symlink():
                        try:
                            p.chmod(0o755)
                        except Exception:
                            pass
        _strip_macos_quarantine(dest_dir)

        (dest_dir / 'llama_cpp.flavor').write_text(accel + '\n', encoding='utf-8')
        print(f"Prebuilt llama.cpp ({accel}) installed in {dest_dir}")
        return True
    except Exception as e:
        # A rejected member or copy failure must leave dest_dir exactly as it was found.
        print(f"Failed to install prebuilt llama.cpp ({accel}): {e}")
        return False
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


# ==============================================================================
# Engine 2: KoboldCpp (Hardware-Tuned via config/hardware.json)
# ==============================================================================
# ==============================================================================
# Engine 2: Unsloth (Editable source install in isolated bin/<plat>/unsloth-venv)
# ==============================================================================
def _torch_index_url_for_hw(hw: Dict[str, Any]) -> Optional[str]:
    """Selects hardware-matched PyTorch wheel index URL from hardware.json."""
    accel = str(hw.get('gpu', {}).get('acceleration', '')).lower()
    if accel == 'cuda':
        ver = _detect_local_cuda_version()
        if ver and ver >= (12, 6):
            return 'https://download.pytorch.org/whl/cu126'
        if ver and ver >= (12, 4):
            return 'https://download.pytorch.org/whl/cu124'
        return 'https://download.pytorch.org/whl/cu121'
    if accel == 'rocm' and get_platform_name() == 'linux':
        return 'https://download.pytorch.org/whl/rocm6.2'
    if accel == 'xpu':
        return 'https://download.pytorch.org/whl/xpu'
    return None


def install_unsloth_source(hw: Dict[str, Any], upgrade: bool = False) -> bool:
    """Installs Unsloth Studio into isolated bin/<plat>/unsloth-venv and runs `unsloth studio setup`."""
    if not is_unsloth_supported(hw):
        print("Skipping unsloth: unsupported platform.")
        return False

    venv_dir = get_unsloth_venv_dir()
    studio_dir = get_unsloth_studio_dir()
    venv_py = venv_dir / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python3')
    unsloth_cli = venv_dir / ('Scripts/unsloth.exe' if os.name == 'nt' else 'bin/unsloth')

    try:
        if not venv_py.is_file():
            venv_dir.parent.mkdir(parents=True, exist_ok=True)
            print(f"Creating isolated Unsloth Studio virtualenv at {venv_dir} ...")
            base_py = getattr(sys, '_base_executable', None) or sys.executable
            subprocess.run([base_py, '-m', 'venv', str(venv_dir)], check=True)

        subprocess.run([str(venv_py), '-m', 'pip', 'install', '--timeout', '60', '--upgrade', 'pip', 'uv'], check=True)

        uv_bin = venv_dir / ('Scripts/uv.exe' if os.name == 'nt' else 'bin/uv')
        torch_idx = _torch_index_url_for_hw(hw)
        accel = str(hw.get('gpu', {}).get('acceleration', '')).lower()
        has_gpu_torch = accel in ('cuda', 'rocm', 'xpu')

        if uv_bin.is_file():
            # Split PyTorch CUDA wheel install from unsloth install:
            # 1) On Windows, uv's default first-index strategy with --torch-backend=auto binds
            #    torchao>=0.13.0 to PyTorch's CUDA index (Linux-only wheels), failing resolution.
            # 2) PyTorch CUDA indices redirect wheels to download-r2.pytorch.org; if that CDN is
            #    unreachable, fall back cleanly to PyPI (Unsloth Studio GGUF serving wraps llama-server).
            if has_gpu_torch:
                torch_cmd = [str(uv_bin), 'pip', 'install', '--python', str(venv_py)]
                if upgrade:
                    torch_cmd.append('--upgrade')
                torch_cmd.extend(['torch', 'torchvision', '--torch-backend=auto'])
                print(f"Installing hardware-matched PyTorch into {venv_dir} ...")
                try:
                    subprocess.run(torch_cmd, check=True)
                except subprocess.CalledProcessError as torch_err:
                    print(
                        f"Warning: Hardware PyTorch install failed ({torch_err}); "
                        "falling back to PyPI wheels (GGUF serving via Unsloth Studio remains supported)."
                    )

            install_cmd = [str(uv_bin), 'pip', 'install', '--python', str(venv_py)]
            if upgrade:
                install_cmd.extend(['--upgrade-package', 'unsloth', '--upgrade-package', 'unsloth-zoo'])
            install_cmd.append('unsloth>=2026.4.1')
        else:
            if has_gpu_torch and torch_idx:
                torch_cmd = [str(venv_py), '-m', 'pip', 'install', '--timeout', '60']
                if upgrade:
                    torch_cmd.append('--upgrade')
                torch_cmd.extend(['--index-url', torch_idx, 'torch', 'torchvision'])
                print(f"Installing hardware-matched PyTorch into {venv_dir} ...")
                try:
                    subprocess.run(torch_cmd, check=True)
                except subprocess.CalledProcessError as torch_err:
                    print(
                        f"Warning: Hardware PyTorch install failed ({torch_err}); "
                        "falling back to PyPI wheels (GGUF serving via Unsloth Studio remains supported)."
                    )

            install_cmd = [str(venv_py), '-m', 'pip', 'install', '--timeout', '60']
            if upgrade:
                install_cmd.append('--upgrade')
            install_cmd.append('unsloth>=2026.4.1')

        print(f"Installing Unsloth Studio into {venv_dir} ...")
        subprocess.run(install_cmd, check=True)

        if not unsloth_cli.is_file():
            raise RuntimeError(f"unsloth CLI not found at {unsloth_cli} after install")

        studio_dir.mkdir(parents=True, exist_ok=True)
        studio_env = {
            **os.environ,
            'UNSLOTH_STUDIO_HOME': str(studio_dir),
            'STUDIO_HOME': str(studio_dir),
            'UNSLOTH_PYTHON': str(venv_py),
        }
        print(f"Running `unsloth studio setup` (UNSLOTH_STUDIO_HOME={studio_dir}) ...")
        subprocess.run([str(unsloth_cli), 'studio', 'setup'], env=studio_env, check=True)

        print(f"Unsloth Studio ready at {unsloth_cli}")
        return True
    except Exception as e:
        print(f"Error installing Unsloth Studio: {e}")
        return False


# ==============================================================================
# Engine 3: Strata (Source build in src/strata via native setup script)
# ==============================================================================
def build_strata_source(hw: Dict[str, Any], upgrade: bool = False) -> bool:
    """Clones/updates Niko1221/Strata into src/strata and compiles only the C++ engine via CMake (no model download)."""
    src_dir = get_strata_dir()
    plat = get_platform_name()
    accel = str(hw.get('gpu', {}).get('acceleration', '')).lower()
    try:
        if not (src_dir / '.git').is_dir():
            print(f"Cloning Strata into {src_dir} ...")
            subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Niko1221/Strata.git', str(src_dir)], check=True)
        elif upgrade:
            print(f"Updating Strata in {src_dir} ...")
            subprocess.run(['git', '-C', str(src_dir), 'pull', '--ff-only'], check=True)

        engine_dir = src_dir / 'engine'
        if plat == 'macos' and (engine_dir / 'metal' / 'CMakeLists.txt').is_file():
            cmake_src = engine_dir / 'metal'
        elif (engine_dir / 'CMakeLists.txt').is_file():
            cmake_src = engine_dir
        else:
            cmake_src = src_dir

        build_dir = src_dir / 'build'
        cmake_args = [
            'cmake', '-S', str(cmake_src), '-B', str(build_dir),
            '-DCMAKE_BUILD_TYPE=Release',
            '-DSTRATA_BUILD_TESTS=OFF',
        ]
        if shutil.which('ninja'):
            cmake_args.extend(['-G', 'Ninja'])

        env = dict(os.environ)
        nvcc_bin = _find_nvcc()
        if accel == 'cuda' and nvcc_bin:
            env['PATH'] = str(Path(nvcc_bin).parent) + os.pathsep + env.get('PATH', '')
            cmake_args.extend([
                '-DSTRATA_ENABLE_CUDA=ON',
                '-DSTRATA_ENABLE_HIP=OFF',
                f'-DCMAKE_CUDA_COMPILER={nvcc_bin}',
            ])
        elif accel == 'rocm':
            cmake_args.extend(['-DSTRATA_ENABLE_HIP=ON', '-DSTRATA_ENABLE_CUDA=OFF'])
        else:
            cmake_args.extend(['-DSTRATA_ENABLE_CUDA=OFF', '-DSTRATA_ENABLE_HIP=OFF'])

        jobs = str(hw.get('build_config', {}).get('parallel_jobs', 4))
        build_cmd = ['cmake', '--build', str(build_dir), '--config', 'Release', '--target', 'strata', '-j', jobs]

        print(f"Building Strata C++ engine via CMake ({cmake_src} -> {build_dir}, zero model download) ...")
        if plat == 'windows':
            msvc = find_windows_msvc(prefer_cuda_compat=(accel == 'cuda'))
            if msvc and msvc != 'PATH':
                cfg_line = f'call "{msvc}" && ' + ' '.join(f'"{a}"' if ' ' in a else a for a in cmake_args)
                bld_line = f'call "{msvc}" && ' + ' '.join(f'"{a}"' if ' ' in a else a for a in build_cmd)
                subprocess.run(cfg_line, shell=True, check=True, env=env)
                subprocess.run(bld_line, shell=True, check=True, env=env)
            else:
                subprocess.run(cmake_args, check=True, env=env)
                subprocess.run(build_cmd, check=True, env=env)
        else:
            subprocess.run(cmake_args, check=True, env=env)
            subprocess.run(build_cmd, check=True, env=env)

        srv_script = get_strata_server_script()
        strata_bin = get_strata_binary()
        if not srv_script.is_file() or not strata_bin.is_file():
            print(f"Strata build incomplete: server={srv_script.is_file()} binary={strata_bin.is_file()}")
            return False
        print(f"Strata built successfully at {strata_bin}")
        return True
    except Exception as e:
        print(f"Error building Strata from source: {e}")
        return False


# ==============================================================================
# Engine 4: Basalt (Source build in src/basalt for NVIDIA CUDA / Ada / Blackwell)
# ==============================================================================
def build_basalt_source(hw: Dict[str, Any], upgrade: bool = False) -> bool:
    """Clones/updates Basalt (Basalt-Ada on sm_89 or jesdga95/basalt otherwise) and builds via CMake."""
    if not is_basalt_supported(hw):
        print("Skipping basalt: requires NVIDIA CUDA GPU with compute capability "
              f"{', '.join(BASALT_SUPPORTED_COMPUTE_CAPS)} (Windows/Linux).")
        return False

    src_dir = get_basalt_dir()
    repo_url = 'https://github.com/KurrynDev13/Basalt-Ada.git' if is_basalt_ada_gpu(hw) else 'https://github.com/jesdga95/basalt.git'
    env = dict(os.environ)
    nvcc_bin = _find_nvcc()
    if nvcc_bin:
        nvcc_dir = str(Path(nvcc_bin).parent)
        env['PATH'] = nvcc_dir + os.pathsep + env.get('PATH', '')

    try:
        if not (src_dir / '.git').is_dir():
            print(f"Cloning Basalt ({repo_url}) into {src_dir} ...")
            subprocess.run(['git', 'clone', '--depth', '1', repo_url, str(src_dir)], check=True)
        elif upgrade:
            print(f"Updating Basalt in {src_dir} ...")
            subprocess.run(['git', '-C', str(src_dir), 'pull', '--ff-only'], check=True)

        build_dir = src_dir / 'build'
        cmake_args = [
            'cmake', '-S', str(src_dir), '-B', str(build_dir),
            '-DCMAKE_BUILD_TYPE=Release', '-DBASALT_MODELS=all',
        ]
        if shutil.which('ninja'):
            cmake_args.extend(['-G', 'Ninja'])
        if nvcc_bin:
            cmake_args.append(f'-DCMAKE_CUDA_COMPILER={nvcc_bin}')
        # Build only the detected arch: cuts compile time and avoids archs Basalt does not support.
        cuda_arch = str(hw.get('gpu', {}).get('cuda_arch', '')).strip()
        if cuda_arch:
            cmake_args.append(f'-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}')

        jobs = str(hw.get('build_config', {}).get('parallel_jobs', 4))
        build_cmd = ['cmake', '--build', str(build_dir), '--config', 'Release', '-j', jobs]

        if get_platform_name() == 'windows':
            msvc = find_windows_msvc(prefer_cuda_compat=True)
            if msvc and msvc != 'PATH':
                cfg_line = f'call "{msvc}" && ' + ' '.join(f'"{a}"' if ' ' in a else a for a in cmake_args)
                bld_line = f'call "{msvc}" && ' + ' '.join(f'"{a}"' if ' ' in a else a for a in build_cmd)
                subprocess.run(cfg_line, shell=True, check=True, env=env)
                subprocess.run(bld_line, shell=True, check=True, env=env)
            else:
                subprocess.run(cmake_args, check=True, env=env)
                subprocess.run(build_cmd, check=True, env=env)
        else:
            subprocess.run(cmake_args, check=True, env=env)
            subprocess.run(build_cmd, check=True, env=env)

        basalt_bin = get_basalt_binary()
        if not basalt_bin.is_file():
            print(f"Basalt build finished but binary not found at {basalt_bin}")
            return False
        print(f"Basalt built successfully at {basalt_bin}")
        return True
    except Exception as e:
        print(f"Error building Basalt from source: {e}")
        return False


# ==============================================================================
# CLI Agents: OpenCode, Claude Code & Codex (Installed directly inside llm-dash .venv)
# ==============================================================================
def is_binary_runnable(bin_path: Path, min_version: Tuple[int, int, int] = (0, 0, 0)) -> bool:
    """Verifies that an executable binary can run and optionally meets min_version."""
    try:
        target_str = str(bin_path)
        if os.name == 'nt' and target_str.lower().endswith(('.cmd', '.bat')):
            res = subprocess.run(['cmd.exe', '/c', target_str, '--version'], capture_output=True, text=True, timeout=5)
        else:
            res = subprocess.run([target_str, '--version'], capture_output=True, text=True, timeout=5)
        if res.returncode != 0:
            return False
        if min_version > (0, 0, 0):
            ver_out = (res.stdout or '') + (res.stderr or '')
            ver = parse_version_tuple(ver_out)
            if ver != (0, 0, 0) and ver < min_version:
                return False
        return True
    except Exception:
        return False


def _find_existing_harness(name: str, venv_dir: Path) -> Optional[Tuple[Path, Tuple[int, int, int], str]]:
    """
    Checks if a compatible harness binary (`claude`, `codex`, `opencode`) already exists on the system outside .venv.
    Returns (binary_path, version_tuple, version_str) if found and meeting HARNESS_MIN_VERSIONS floor; else None.
    """
    from src.common.paths import HARNESS_MIN_VERSIONS
    floor = HARNESS_MIN_VERSIONS.get(name, (0, 0, 0))
    resolved_venv = venv_dir.resolve()

    candidates: List[Path] = []
    which_bin = shutil.which(name)
    if which_bin:
        candidates.append(Path(which_bin))

    # Check common system bin locations if missing from current shell PATH
    if os.name != 'nt':
        home = Path.home()
        for extra in [
            home / '.local' / 'bin' / name,
            home / '.npm-global' / 'bin' / name,
            Path('/usr/local/bin') / name,
        ]:
            if extra.is_file() and extra not in candidates:
                candidates.append(extra)
    else:
        appdata = os.environ.get('APPDATA')
        if appdata:
            npm_win = Path(appdata) / 'npm' / f'{name}.cmd'
            if npm_win.is_file() and npm_win not in candidates:
                candidates.append(npm_win)

    for cand in candidates:
        try:
            cand_resolved = cand.resolve()
            if resolved_venv in cand_resolved.parents or resolved_venv == cand_resolved:
                continue

            target_str = str(cand_resolved) if cand.suffix.lower() not in ('.cmd', '.bat') else str(cand)
            argv = ['cmd.exe', '/c', target_str, '--version'] if os.name == 'nt' and target_str.lower().endswith(('.cmd', '.bat')) else [target_str, '--version']
            res = subprocess.run(argv, capture_output=True, text=True, timeout=5)
            if res.returncode == 0:
                raw_out = (res.stdout or '') + (res.stderr or '')
                ver = parse_version_tuple(raw_out)
                if ver != (0, 0, 0) and ver >= floor:
                    first_line = raw_out.strip().splitlines()[0] if raw_out.strip() else f"v{ver[0]}.{ver[1]}.{ver[2]}"
                    return cand, ver, first_line
        except Exception:
            continue
    return None


def _link_existing_harness_into_venv(venv_dir: Path, name: str, existing_bin: Path) -> bool:
    """
    Creates a symlink or executable wrapper shim inside `<venv_dir>/bin` or `<venv_dir>/Scripts`
    pointing to `existing_bin`, avoiding duplicate npm installations.
    """
    from src.common.paths import HARNESS_MIN_VERSIONS
    floor = HARNESS_MIN_VERSIONS.get(name, (0, 0, 0))
    is_win = os.name == 'nt' or get_platform_name() == 'windows'
    venv_bin_dir = venv_dir / ('Scripts' if is_win else 'bin')
    venv_bin_dir.mkdir(parents=True, exist_ok=True)

    target = venv_bin_dir / (f'{name}.cmd' if is_win else name)
    target.unlink(missing_ok=True)

    if is_win:
        resolved_str = str(existing_bin.resolve() if existing_bin.is_file() else existing_bin)
        target.write_text(f'@echo off\r\n"{resolved_str}" %*\r\n', encoding='utf-8')
    else:
        try:
            target.symlink_to(existing_bin)
        except OSError:
            target.write_text(f'#!/usr/bin/env bash\nexec "{existing_bin.resolve()}" "$@"\n', encoding='utf-8')
            target.chmod(0o755)

    return is_binary_runnable(target, min_version=floor)


def _install_opencode_into_venv(venv_dir: Path, non_interactive: bool = False) -> bool:
    """
    Installs OpenCode v2 CLI (`@opencode/cli@latest`, >= 2.0.0 architecture) directly inside the
    llm-dash virtualenv (`.venv/bin/opencode` on Linux/macOS or `.venv/Scripts/opencode.exe` on Windows).
    Purges legacy v1 (`~/.opencode`, `opencode-ai` 1.x, or `< 2.0.0`) binaries and prioritizes npm `@opencode/cli@latest`.
    """
    plat = get_platform_name()
    is_win = (os.name == 'nt' or plat == 'windows')
    venv_bin_dir = venv_dir / ('Scripts' if is_win else 'bin')
    venv_bin_dir.mkdir(parents=True, exist_ok=True)
    exe_name = get_executable_name('opencode')
    target_bin = venv_bin_dir / exe_name
    win_cmd_wrapper = venv_bin_dir / 'opencode.cmd'

    # Purge legacy v1 ~/.opencode installation directory and stale v1 node_modules if present
    for legacy_dir in (
        Path.home() / '.opencode',
        Path.home() / '.config' / 'opencode' / 'node_modules' / '@opencode-ai',
        venv_dir / 'node_modules' / 'opencode-ai',
        venv_dir / 'node_modules' / '@opencode-ai',
        venv_dir / 'node_modules' / 'opencode-linux-x64',
        venv_dir / 'node_modules' / 'opencode-linux-x64-baseline',
        venv_dir / 'node_modules' / 'opencode-linux-arm64',
        venv_dir / 'node_modules' / 'opencode-darwin-arm64',
        venv_dir / 'node_modules' / 'opencode-darwin-x64',
        venv_dir / 'node_modules' / 'opencode-darwin-x64-baseline',
        venv_dir / 'node_modules' / 'opencode-windows-x64',
        venv_dir / 'node_modules' / 'opencode-windows-x64-baseline',
        venv_dir / 'node_modules' / 'opencode-windows-arm64',
    ):
        if legacy_dir.is_dir():
            shutil.rmtree(legacy_dir, ignore_errors=True)

    # Purge cached npx v1 opencode-ai directories across Linux/macOS (~/.npm/_npx) and Windows (LocalAppData/npm-cache/_npx)
    npx_roots = [Path.home() / '.npm' / '_npx']
    local_appdata = os.environ.get('LOCALAPPDATA')
    if local_appdata:
        npx_roots.append(Path(local_appdata) / 'npm-cache' / '_npx')
    for npx_root in npx_roots:
        if npx_root.is_dir():
            for sub in npx_root.iterdir():
                if (sub / 'node_modules' / 'opencode-ai').is_dir():
                    shutil.rmtree(sub, ignore_errors=True)

    # Also clean ~/.config/opencode/package.json if it pins legacy @opencode-ai/plugin 1.x
    cfg_pkg = Path.home() / '.config' / 'opencode' / 'package.json'
    if cfg_pkg.is_file():
        try:
            txt = cfg_pkg.read_text(encoding='utf-8')
            if '@opencode-ai/plugin' in txt:
                cfg_pkg.unlink(missing_ok=True)
                (Path.home() / '.config' / 'opencode' / 'package-lock.json').unlink(missing_ok=True)
                shutil.rmtree(Path.home() / '.config' / 'opencode' / 'node_modules', ignore_errors=True)
        except Exception:
            pass

    for existing_candidate in (target_bin, win_cmd_wrapper):
        if existing_candidate.is_file() or existing_candidate.is_symlink():
            if is_binary_runnable(existing_candidate, min_version=(2, 0, 0)):
                print(f"OpenCode v2 CLI already present and runnable in venv at {existing_candidate}")
                return True
            print(f"Existing OpenCode binary at {existing_candidate} is legacy v1 (< 2.0.0) or failed check; upgrading to OpenCode v2...")
            existing_candidate.unlink(missing_ok=True)

    # Check for existing system OpenCode installation outside .venv
    existing_sys = _find_existing_harness('opencode', venv_dir)
    if existing_sys:
        sys_bin, sys_ver, sys_str = existing_sys
        print(f"\nFound existing OpenCode v2 CLI on system: {sys_bin} ({sys_str})")
        ans = _prompt_choice(
            "Link existing OpenCode v2 to avoid re-downloading via npm? (y/n)",
            ['y', 'yes', 'n', 'no'],
            default='y',
            non_interactive=non_interactive,
        )
        if ans in ('y', 'yes'):
            if _link_existing_harness_into_venv(venv_dir, 'opencode', sys_bin):
                print(f"Linked existing OpenCode v2 CLI into venv.")
                return True
            print("Linking failed; falling back to fresh installation...")

    # 1. Primary: install OpenCode v2 via npm scoped to venv_dir (`npm install --prefix <venv_dir> @opencode/cli@latest`)
    npm_exe = shutil.which('npm')
    if npm_exe:
        print(f"Installing OpenCode v2 CLI into {venv_dir} via npm (@opencode/cli@latest)...")
        try:
            subprocess.run([npm_exe, 'install', '--prefix', str(venv_dir), '@opencode/cli@latest'], check=True)
            npm_bin = venv_dir / 'node_modules' / '.bin' / ('opencode.cmd' if is_win else 'opencode')
            installed_pkg_bin = venv_dir / 'node_modules' / '@opencode' / 'cli' / 'bin' / 'opencode.exe'
            if not installed_pkg_bin.is_file():
                installed_pkg_bin = venv_dir / 'node_modules' / '@opencode' / 'cli' / 'bin' / exe_name

            if is_win:
                # On Windows, installed_pkg_bin is the native PE executable (node_modules\@opencode\cli\bin\opencode.exe).
                # Copy it directly to .venv\Scripts\opencode.exe and write a clean opencode.cmd wrapper pointing to it.
                if installed_pkg_bin.is_file():
                    shutil.copy2(installed_pkg_bin, target_bin)
                    win_cmd_wrapper.write_text(f'@echo off\r\n"{target_bin}" %*\r\n', encoding='utf-8')
                    check_target = target_bin
                elif npm_bin.is_file():
                    check_target = npm_bin
                else:
                    check_target = None
            else:
                src_bin = npm_bin if (npm_bin.is_file() or npm_bin.is_symlink()) else (installed_pkg_bin if installed_pkg_bin.is_file() else None)
                if src_bin:
                    if target_bin.exists() or target_bin.is_symlink():
                        target_bin.unlink(missing_ok=True)
                    target_bin.symlink_to(src_bin)
                    try:
                        resolved_bin = src_bin.resolve()
                        resolved_bin.chmod(0o755)
                        _strip_macos_quarantine(resolved_bin)
                    except Exception:
                        pass
                    _strip_macos_quarantine(venv_dir / 'node_modules' / '@opencode')
                    check_target = target_bin
                else:
                    check_target = None

            if check_target and is_binary_runnable(check_target, min_version=(2, 0, 0)):
                print(f"OpenCode v2 installed and verified in venv via npm ({check_target}).")
                return True
        except Exception as e:
            print(f"Warning: venv npm install failed: {e}")

    # 2. Secondary fallback: download official standalone v2 binary release from GitHub
    api_url = "https://api.github.com/repos/anomalyco/opencode/releases"
    req = urllib.request.Request(api_url, headers={'User-Agent': 'llmCode-Installer/1.0'})
    try:
        with urllib.request.urlopen(req, timeout=12, context=get_ssl_context()) as r:
            releases = json.loads(r.read())
        rel = None
        if isinstance(releases, list):
            for candidate_rel in releases:
                tag = str(candidate_rel.get('tag_name', ''))
                if parse_version_tuple(tag) >= (2, 0, 0):
                    rel = candidate_rel
                    break
            if not rel and releases:
                rel = releases[0]
        elif isinstance(releases, dict):
            rel = releases

        arch_is_arm = platform.machine().lower() in ('arm64', 'aarch64')
        arch_tok = 'arm64' if arch_is_arm else 'x64'
        plat_tok = 'windows' if plat == 'windows' else ('darwin' if plat == 'macos' else 'linux')

        is_musl = False
        if plat == 'linux':
            is_musl = any(Path(p).is_file() for p in ['/lib/ld-musl-x86_64.so.1', '/lib/ld-musl-aarch64.so.1'])

        candidates = []
        for asset in (rel or {}).get('assets', []):
            aname = asset.get('name', '').lower()
            if not aname.endswith(('.zip', '.tar.gz', '.tgz')):
                continue
            if plat_tok not in aname or arch_tok not in aname:
                continue
            if any(k in aname for k in ('desktop', '.deb', '.rpm', '.appimage')):
                continue
            score = 10
            if is_musl and 'musl' in aname:
                score += 20
            elif not is_musl and 'musl' in aname:
                score -= 100  # Avoid musl on glibc systems
            if 'baseline' in aname:
                score -= 10
            if aname in (f"opencode-{plat_tok}-{arch_tok}.tar.gz", f"opencode-{plat_tok}-{arch_tok}.zip"):
                score += 50
            candidates.append((score, asset))

        candidates.sort(key=lambda x: x[0], reverse=True)
        matched_asset = candidates[0][1] if candidates and candidates[0][0] > 0 else None

        if matched_asset:
            tmp_archive = venv_bin_dir / matched_asset['name']
            download_file(matched_asset['browser_download_url'], tmp_archive)
            extract_tmp = venv_bin_dir / '_opencode_tmp'
            extract_tmp.mkdir(parents=True, exist_ok=True)
            if tmp_archive.name.endswith('.zip'):
                _safe_extract_zip(tmp_archive, extract_tmp)
            else:
                _safe_extract_tar(tmp_archive, extract_tmp)
            tmp_archive.unlink(missing_ok=True)

            for p in extract_tmp.rglob(exe_name):
                if p.is_file():
                    shutil.move(str(p), str(target_bin))
                    if os.name != 'nt':
                        target_bin.chmod(0o755)
                    _strip_macos_quarantine(target_bin)
                    break
            shutil.rmtree(extract_tmp, ignore_errors=True)
            if target_bin.is_file() and is_binary_runnable(target_bin, min_version=(2, 0, 0)):
                print(f"OpenCode v2 installed into venv at: {target_bin}")
                return True
    except Exception:
        pass

    print("Manual guidance for OpenCode v2: Ensure Node.js & npm (https://nodejs.org) are installed (`npm install -g @opencode/cli@latest`).")
    return False


# npm package per npm-scoped harness; floors live in src.common.paths.HARNESS_MIN_VERSIONS.
NPM_HARNESS_PACKAGES = {
    'claude': '@anthropic-ai/claude-code',
    'codex': '@openai/codex',
}


def _install_npm_harness(venv_dir: Path, name: str, non_interactive: bool = False) -> bool:
    """
    Installs an npm harness CLI (`claude`, `codex`) scoped to the llm-dash .venv (`npm install --prefix <venv>`)
    or links to an existing system installation, and exposes it as `.venv/bin/<name>` (symlink)
    or `.venv/Scripts/<name>.cmd` (wrapper) so discovery and PATH-free launches work identically to OpenCode.
    """
    from src.common.paths import HARNESS_MIN_VERSIONS
    pkg = NPM_HARNESS_PACKAGES[name]
    floor = HARNESS_MIN_VERSIONS.get(name, (0, 0, 0))
    is_win = os.name == 'nt'
    venv_bin_dir = venv_dir / ('Scripts' if is_win else 'bin')
    venv_bin_dir.mkdir(parents=True, exist_ok=True)
    target = venv_bin_dir / (f'{name}.cmd' if is_win else name)
    if (target.is_file() or target.is_symlink()) and is_binary_runnable(target, min_version=floor):
        print(f"{name} CLI already present and runnable in venv at {target}")
        return True

    # Check for existing system installation outside .venv
    existing_sys = _find_existing_harness(name, venv_dir)
    if existing_sys:
        sys_bin, sys_ver, sys_str = existing_sys
        print(f"\nFound existing {name} CLI on system: {sys_bin} ({sys_str})")
        ans = _prompt_choice(
            f"Link existing {name} to avoid re-downloading via npm? (y/n)",
            ['y', 'yes', 'n', 'no'],
            default='y',
            non_interactive=non_interactive,
        )
        if ans in ('y', 'yes'):
            if _link_existing_harness_into_venv(venv_dir, name, sys_bin):
                print(f"Linked existing {name} CLI into venv at {target}.")
                return True
            print("Linking failed; falling back to fresh installation...")

    npm_exe = shutil.which('npm')
    if not npm_exe:
        print(f"npm not found; install Node.js >= 18 (https://nodejs.org) then rerun setup to get {pkg}.")
        return False
    print(f"Installing {pkg}@latest into {venv_dir} via npm...")
    try:
        subprocess.run([npm_exe, 'install', '--prefix', str(venv_dir), f'{pkg}@latest'], check=True)
    except Exception as e:
        print(f"Warning: npm install of {pkg} failed: {e}")
        return False
    npm_bin = venv_dir / 'node_modules' / '.bin' / (f'{name}.cmd' if is_win else name)
    if not (npm_bin.is_file() or npm_bin.is_symlink()):
        print(f"Warning: {npm_bin} missing after npm install.")
        return False
    target.unlink(missing_ok=True)
    if is_win:
        target.write_text(f'@echo off\r\n"{npm_bin.resolve()}" %*\r\n', encoding='utf-8')
    else:
        target.symlink_to(npm_bin.resolve())
        _strip_macos_quarantine(venv_dir / 'node_modules' / pkg.split('/')[0])
    ok = is_binary_runnable(target, min_version=floor)
    print(f"{name} CLI {'installed and verified' if ok else 'installed but failed version check'} at {target}")
    return ok


def _purge_aider(venv_python: str, venv_dir: Path) -> None:
    """Removes the retired Aider harness (aider-chat) from existing .venv installs; litellm is kept for the proxy fallback."""
    aider_bin = venv_dir / ('Scripts' if os.name == 'nt' else 'bin') / get_executable_name('aider')
    if not aider_bin.exists():
        return
    print("Removing retired Aider harness (aider-chat) from llm-dash .venv...")
    subprocess.run([venv_python, '-m', 'pip', 'uninstall', '-y', '-q', 'aider-chat'], check=False)
    aider_bin.unlink(missing_ok=True)


def _ensure_npm_available(non_interactive: bool = False) -> Optional[str]:
    """Ensures npm is available, offering package manager auto-install if missing."""
    npm_exe = shutil.which('npm')
    if npm_exe:
        return npm_exe
    plat = get_platform_name()
    cmd = _pkg_install_cmd(plat, 'nodejs')
    if not cmd:
        return None
    print("\nNode.js and npm are required for Claude Code, Codex, and npm-based MCP servers.")
    ans = _prompt_choice(
        f"Install Node.js & npm via {' '.join(cmd[:3])}? (y/n)",
        ['y', 'yes', 'n', 'no'],
        default='y',
        non_interactive=non_interactive,
    )
    if ans in ('y', 'yes'):
        print(f"Running: {' '.join(cmd)}...")
        try:
            subprocess.run(cmd, check=False)
        except Exception as e:
            print(f"Failed to run package manager for Node.js: {e}")
        found_npm = shutil.which('npm')
        if not found_npm and os.name == 'nt':
            # P2-4: winget updates registry PATH, not this process's PATH; probe default install location.
            for cand in (
                Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'nodejs' / 'npm.cmd',
                Path(os.environ.get('LOCALAPPDATA', '')) / 'Programs' / 'nodejs' / 'npm.cmd',
            ):
                if cand.is_file():
                    return str(cand)
        return found_npm
    return shutil.which('npm')


def _ensure_litellm_proxy(venv_python: str) -> bool:
    """Installs `litellm[proxy]`, the Anthropic/Responses translation layer for engines lacking native endpoints."""
    res = subprocess.run([venv_python, '-c', 'import litellm.proxy.proxy_server'], capture_output=True)
    if res.returncode == 0:
        return True
    print("Installing LiteLLM proxy (litellm[proxy]>=1.40.0,<2.0) into llm-dash .venv...")
    return subprocess.run([venv_python, '-m', 'pip', 'install', '-q', '--no-warn-script-location', 'litellm[proxy]>=1.40.0,<2.0'], check=False).returncode == 0


def _venv_uvx_path() -> Path:
    """Absolute path of `uvx` inside the llm-dash .venv (Scripts/ on Windows, bin/ elsewhere).

    WHY: harnesses are launched with an inherited PATH that often lacks the venv script directory, so a
    bare `uvx` command string in a written MCP config silently fails to spawn; pinning the venv copy keeps
    python-based MCP servers working. Callers fall back to the bare name when this file is absent.
    """
    return REPO_ROOT / 'src' / 'LLMServer' / '.venv' / ('Scripts/uvx.exe' if os.name == 'nt' else 'bin/uvx')


def _ensure_uv_available(non_interactive: bool = False) -> Optional[str]:
    """Ensures `uvx` is available for Python-based MCP servers (`fetch`, `git`, `sqlite`, `pptx`, `repowise`)."""
    venv_uvx = _venv_uvx_path()
    uvx_exe = str(venv_uvx) if venv_uvx.is_file() else shutil.which('uvx')
    if uvx_exe:
        return uvx_exe
    print("\nuvx (`uv`) is required for Python-based MCP servers.")
    ans = _prompt_choice(
        "Install `uv` via pip now? (y/n)",
        ['y', 'yes', 'n', 'no'],
        default='y',
        non_interactive=non_interactive,
    )
    if ans in ('y', 'yes'):
        try:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], check=False)
        except Exception as e:
            print(f"Failed to install uv via pip: {e}")
    return shutil.which('uvx')


def setup_mcp_servers(non_interactive: bool = False) -> Dict[str, Any]:
    """
    Configures optional Model Context Protocol (MCP) servers across OpenCode, Claude Code, and Codex.
    Follows a 2-tier design:
      - Tier 1: Zero-config local servers (uvx / npx)
      - Tier 2: Cloud / API-key servers (GitHub, Brave Search, Tavily, Firecrawl)
    Strict opt-in: writes only selected servers; persists to config/config.json under 'mcp'.
    """
    from src.common.harness_config import (
        DEFAULT_MCP_CATALOG,
        write_claude_mcp_config,
        write_codex_mcp_config,
        write_opencode_mcp_config,
    )
    from src.common.paths import MCP_SECRETS_FILE, load_config, save_config, write_secret

    print("\n=== Model Context Protocol (MCP) Servers Setup (Optional) ===")
    print("MCP servers give your coding agents (OpenCode, Claude Code, Codex) tools for")
    print("web fetching, library docs search, document manipulation (docx/xlsx/pptx), browser automation, and reasoning.\n")

    tier1_keys = [k for k, v in DEFAULT_MCP_CATALOG.items() if v.get('tier') == 1]
    tier2_keys = [k for k, v in DEFAULT_MCP_CATALOG.items() if v.get('tier') == 2]

    selected_servers: Dict[str, Dict[str, Any]] = {}

    if non_interactive:
        cfg = load_config()
        mcp_data = cfg.get('mcp', {})
        enabled = mcp_data.get('enabled_servers', [])
        saved_servers = mcp_data.get('servers', {})
        if enabled:
            selected_servers = {k: v for k, v in saved_servers.items() if k in enabled}
        else:
            from src.common.harness_config import RECOMMENDED_MCP_SERVERS
            for k in RECOMMENDED_MCP_SERVERS:
                if k in DEFAULT_MCP_CATALOG:
                    spec = DEFAULT_MCP_CATALOG[k]
                    selected_servers[k] = {
                        'command': spec['command'],
                        'args': list(spec['args']),
                    }
    else:
        print("[Tier 1] Zero-Config Coding, Research & Document Servers (No API keys needed):")
        for i, k in enumerate(tier1_keys, 1):
            spec = DEFAULT_MCP_CATALOG[k]
            cmd = spec['command']
            desc = spec['description']
            print(f"  [{i}] {k:20s} - {desc} ({cmd})")
        print("\nTier 1 options:")
        print(f"  [S] Keep all disabled (Default / Recommended - toggle on as needed)")
        print(f"  [A] Enable ALL {len(tier1_keys)} Tier 1 servers")
        print("  [C] Custom select specific servers (comma-separated, e.g. 1,2,3,4)")

        ans = _prompt_choice("Select Tier 1 option (S/A/C)", ['s', 'skip', 'a', 'all', 'c', 'custom'], default='s', non_interactive=non_interactive).lower()

        chosen_tier1 = []
        if ans in ('a', 'all'):
            chosen_tier1 = tier1_keys
        elif ans in ('c', 'custom'):
            try:
                raw_pick = input("Enter numbers to enable (e.g. 1,2,4,5): ").strip()
                for part in raw_pick.replace(' ', ',').split(','):
                    if part.isdigit():
                        idx = int(part) - 1
                        if 0 <= idx < len(tier1_keys):
                            chosen_tier1.append(tier1_keys[idx])
            except (EOFError, KeyboardInterrupt):
                chosen_tier1 = []

        for k in chosen_tier1:
            spec = DEFAULT_MCP_CATALOG[k]
            selected_servers[k] = {
                'command': spec['command'],
                'args': list(spec['args']),
            }

        print("\n[Tier 2] Cloud & API-Key Coding & Research Servers (Optional):")
        for k in tier2_keys:
            spec = DEFAULT_MCP_CATALOG[k]
            desc = spec['description']
            env_var = spec.get('env_var', '')
            print(f"  - {k:15s} : {desc} (env: {env_var})")

        ans2 = _prompt_choice("Configure Tier 2 cloud servers? (y/n)", ['y', 'yes', 'n', 'no'], default='n', non_interactive=non_interactive).lower()
        if ans2 in ('y', 'yes'):
            for k in tier2_keys:
                spec = DEFAULT_MCP_CATALOG[k]
                env_var = spec.get('env_var', '')
                try:
                    # P1-6: hidden input — API keys must not echo to terminal/scrollback.
                    val = getpass.getpass(f"Enter API key for {k} (input hidden; press Enter to set via ${env_var} later, or 'skip'): ").strip()
                except (EOFError, KeyboardInterrupt):
                    val = 'skip'
                if val.lower() != 'skip':
                    entry: Dict[str, Any] = {
                        'command': spec['command'],
                        'args': list(spec['args']),
                    }
                    if val:
                        entry['env'] = {env_var: val}
                    selected_servers[k] = entry

    # P1-6: persist via save_config() even when config.json does not exist yet, and strip env
    # secrets out of the JSON into write_secret()-protected mcp_secrets.json (re-hydrated by
    # get_configured_mcp_servers()). selected_servers keeps its in-memory `env` for this run's
    # harness sync; only the persisted copy is secret-free.
    persist_servers: Dict[str, Dict[str, Any]] = {}
    stripped_secrets: Dict[str, Dict[str, str]] = {}
    for name, entry in selected_servers.items():
        vv = dict(entry)
        env_vals = vv.pop('env', None)
        if isinstance(env_vals, dict):
            safe_env = {ek: ev for ek, ev in env_vals.items() if ev}
            if safe_env:
                stripped_secrets[name] = safe_env
        persist_servers[name] = vv
    cfg_obj = load_config()
    cfg_obj['mcp'] = {
        'enabled_servers': list(persist_servers.keys()),
        'servers': persist_servers,
    }
    save_config(cfg_obj)
    if stripped_secrets:
        try:
            existing: Dict[str, Any] = {}
            if MCP_SECRETS_FILE.is_file():
                loaded = json.loads(MCP_SECRETS_FILE.read_text(encoding='utf-8'))
                if isinstance(loaded, dict):
                    existing = loaded
            for name, env_map in stripped_secrets.items():
                merged = dict(existing.get(name) or {})
                merged.update(env_map)
                existing[name] = merged
            write_secret(MCP_SECRETS_FILE, json.dumps(existing, indent=2))
        except Exception as exc:
            print(f"WARNING: could not persist MCP secrets to '{MCP_SECRETS_FILE}': {exc}", file=sys.stderr)

    if any(spec.get('command') == 'uvx' for spec in selected_servers.values()):
        _ensure_uv_available(non_interactive=non_interactive)

    # Pin the venv's absolute uvx into only the entries handed to harness writers: those processes
    # inherit a PATH that frequently lacks the venv script dir, so bare 'uvx' fails to spawn. The
    # config.json copy persisted above keeps the portable spelling for machines without this venv.
    venv_uvx = _venv_uvx_path()
    if venv_uvx.is_file():
        for entry in selected_servers.values():
            if entry.get('command') == 'uvx':
                entry['command'] = str(venv_uvx)

    user_home = Path.home()

    from src.common.paths import get_selected_agents
    selected = get_selected_agents()
    # C3: setup/check-update syncs MCP server entries ONLY — endpoint/model/provider keys are
    # written by the deploy-time direct merge (write_claude_settings / write_codex_default_config)
    # and reverted on stop. Never write local overrides here; never create llmcode.* shims/profiles.
    if 'opencode' in selected:
        write_opencode_mcp_config(home=user_home, mcp_servers=selected_servers)
    if 'codex' in selected:
        write_codex_mcp_config(user_home, mcp_servers=selected_servers)
    if 'claude' in selected:
        write_claude_mcp_config(user_home, mcp_servers=selected_servers)

    enabled_list = list(selected_servers.keys())
    target_names = [h for h in selected if h in ('opencode', 'claude', 'codex')]
    if enabled_list and target_names:
        print(f"Configured and enabled {len(enabled_list)} MCP servers across {', '.join(target_names)}: {', '.join(enabled_list)}")
    elif not target_names:
        print("MCP servers: skipped harness sync (no harnesses selected).")
    else:
        print("MCP servers: strict opt-in retained (0 servers enabled across harnesses).")

    return selected_servers


_HARNESS_TOKEN_MAP = {
    '1': 'opencode',
    'opencode': 'opencode',
    '2': 'claude',
    'claude': 'claude',
    '3': 'codex',
    'codex': 'codex',
}


def parse_harness_selection(raw: str) -> Optional[List[str]]:
    """Parses harness setup input (`all`, `skip`, or comma/space-separated `1`/`2`/`3`/`opencode`/`claude`/`codex`)."""
    cleaned = raw.strip().lower()
    if not cleaned or cleaned in ('a', 'all'):
        return ['opencode', 'claude', 'codex']
    if cleaned in ('s', 'skip', 'skip all', 'none'):
        return []
    tokens = [t for t in re.split(r'[\s,]+', cleaned) if t]
    chosen: List[str] = []
    for tok in tokens:
        mapped = _HARNESS_TOKEN_MAP.get(tok)
        if not mapped:
            return None
        if mapped not in chosen:
            chosen.append(mapped)
    return [h for h in ('opencode', 'claude', 'codex') if h in chosen]


def install_cli_agents(venv_python: str, non_interactive: bool = False) -> List[str]:
    """Prompts user to install OpenCode, Claude Code, and/or Codex individually or together inside llm-dash .venv."""
    from src.common.paths import save_selected_agents

    venv_dir = REPO_ROOT / 'src' / 'LLMServer' / '.venv'
    _purge_aider(venv_python, venv_dir)
    print("\n=== CLI Coding Agents Setup (Installed in llm-dash .venv) ===")
    print("  [1] opencode  - OpenCode v2 CLI")
    print("  [2] claude    - Claude Code CLI")
    print("  [3] codex     - OpenAI Codex CLI")
    print("  [A] All (opencode, claude, codex) (Recommended)")
    print("  [S] Skip all")

    selected: List[str] = ['opencode', 'claude', 'codex']
    if not non_interactive and sys.stdin.isatty():
        while True:
            try:
                raw = input("Select harness(es) (e.g. a, s, 1, 2, 3, or 1,2) [a]: ")
            except EOFError:
                raw = 'a'
            parsed = parse_harness_selection(raw)
            if parsed is not None:
                selected = parsed
                break
            print("Invalid choice. Enter 'a' (all), 's' (skip all), or comma-separated 1/2/3/opencode/claude/codex.")

    save_selected_agents(selected)

    if not selected:
        print("Skipping CLI coding agent installation.")
        return selected

    if 'opencode' in selected:
        print("\nInstalling OpenCode CLI into llm-dash .venv...")
        _install_opencode_into_venv(venv_dir, non_interactive=non_interactive)
        setup_opencode_orchestrator()

    if 'claude' in selected or 'codex' in selected:
        _ensure_npm_available(non_interactive)
        _ensure_litellm_proxy(venv_python)
        for name in ('claude', 'codex'):
            if name in selected:
                _install_npm_harness(venv_dir, name, non_interactive=non_interactive)

    return selected


def setup_opencode_orchestrator():
    """Ensures antigravity-skill-orchestrator skill is present in ~/.config/opencode/skills."""
    src_skill = REPO_ROOT / 'src' / 'common' / 'skills' / 'antigravity-skill-orchestrator' / 'SKILL.md'
    if not src_skill.is_file():
        return
    dest_dir = Path.home() / '.config' / 'opencode' / 'skills' / 'antigravity-skill-orchestrator'
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_skill = dest_dir / 'SKILL.md'
    try:
        shutil.copy2(src_skill, dest_skill)
    except Exception:
        pass





def setup_agent_configs(home: Optional[Path] = None, port: int = 8080, non_interactive: bool = False) -> Dict[str, Path]:
    """
    C3 harness sync at setup/check-update time: MCP server entries ONLY in `~/.claude.json` and
    Codex config, plus removal of legacy isolated llmCode files/shims. Endpoint/model overrides are
    deliberately written at deploy time via direct merge into the user's real global configs.
    """
    from src.common.harness_config import setup_all_agent_configs
    from src.common.paths import get_selected_agents
    selected = get_selected_agents()
    print("\n=== Coding Agent Configurations (Claude Code & Codex) ===")
    if not any(h in selected for h in ('claude', 'codex')):
        print("  Skipped (neither Claude Code nor Codex selected).")
        return {}
    try:
        written = setup_all_agent_configs(home=home, port=port, non_interactive=non_interactive, selected_agents=selected)
        if 'claude_mcp' in written:
            print(f"  ✓ Claude MCP sync      : {written.get('claude_mcp')}")
        if 'codex_mcp' in written:
            print(f"  ✓ Codex MCP sync       : {written.get('codex_mcp')} (endpoint/model merged at deploy time)")
        return written
    except Exception as e:
        print(f"  Warning: failed to configure agent MCP servers: {e}")
        return {}


def render_desktop_entry(repo_root: Path = REPO_ROOT) -> Optional[Path]:
    """Renders bin/llmCode.desktop from bin/llmCode.desktop.in with absolute paths."""
    in_file = repo_root / 'bin' / 'llmCode.desktop.in'
    out_file = repo_root / 'bin' / 'llmCode.desktop'
    if not in_file.is_file():
        return None
    try:
        content = in_file.read_text(encoding='utf-8')
        rendered = content.replace('@LLMCODE_DIR@', str(repo_root.resolve()))
        out_file.write_text(rendered, encoding='utf-8')
        if os.name != 'nt':
            try:
                out_file.chmod(0o755)
            except Exception:
                pass
        return out_file
    except Exception as e:
        print(f"Warning: Failed to render desktop entry: {e}")
        return None


def install_mlx_lm(upgrade: bool = False) -> bool:
    """Installs or upgrades mlx-lm inside the isolated bin/macos/mlx-venv on Apple Silicon."""
    if not is_apple_silicon():
        print("Skipping mlx-lm: requires Apple Silicon (macOS arm64).")
        return False

    venv_dir = get_mlx_venv_dir()
    venv_py = venv_dir / 'bin' / 'python3'
    try:
        if not venv_py.is_file():
            venv_dir.parent.mkdir(parents=True, exist_ok=True)
            print(f"Creating isolated MLX virtualenv at {venv_dir} ...")
            base_py = getattr(sys, '_base_executable', None) or sys.executable
            subprocess.run([base_py, '-m', 'venv', str(venv_dir)], check=True)

        pip_cmd = [str(venv_py), '-m', 'pip', 'install']
        if upgrade:
            pip_cmd.append('--upgrade')
        print("Installing mlx-lm into bin/macos/mlx-venv ...")
        subprocess.run([str(venv_py), '-m', 'pip', 'install', '--upgrade', 'pip'], check=True)
        subprocess.run(pip_cmd + ['mlx-lm'], check=True)
        subprocess.run([str(venv_py), '-c', 'import mlx_lm'], check=True, capture_output=True)
        print(f"mlx-lm ready at {venv_py}")
        return True
    except Exception as e:
        print(f"Error installing mlx-lm: {e}")
        return False


# ==============================================================================
# Full Uninstaller (--uninstall)
# ==============================================================================
def _remove_tree_readonly(target: Path) -> List[Path]:
    """Removes `target` recursively, retrying entries blocked by the Windows read-only bit.

    WHY: git object packs (.git/objects/pack/*) ship read-only and shutil.rmtree(ignore_errors=True)
    hides that, so an uninstall can report success while directories survive on disk. Failures are
    returned rather than swallowed; 3.12 renamed rmtree's onerror callback to onexc with a different
    signature (bare exception instead of exc_info), hence the explicit version branch below.
    Returns every path that could not be removed, plus what is still inside `target`.
    """
    failures: List[Path] = []

    def _clear_and_retry(func: Any, path: str) -> None:
        os.chmod(path, stat.S_IWRITE)
        func(path)

    if sys.version_info >= (3, 12):
        # onexc(func, path, exc) -- Python 3.12+ only; exc is unused because the retry is unconditional.
        def _on_exc(func: Any, path: str, exc: BaseException) -> None:
            try:
                _clear_and_retry(func, path)
            except OSError:
                failures.append(Path(str(path)))

        shutil.rmtree(target, onexc=_on_exc)
    else:
        # onerror(func, path, exc_info) -- Python 3.10/3.11 spelling; exc_info likewise unused.
        def _on_error(func: Any, path: str, exc_info: Tuple[type, BaseException, Any]) -> None:
            try:
                _clear_and_retry(func, path)
            except OSError:
                failures.append(Path(str(path)))

        shutil.rmtree(target, onerror=_on_error)

    if target.exists():
        leftovers = sorted(target.iterdir()) if target.is_dir() else [target]
        failures.extend(leftovers or [target])
    return failures


def uninstall_all(
    repo_root: Optional[Path] = None,
    non_interactive: bool = False,
    remove_models: bool = False,
) -> bool:
    """
    Uninstalls llmCode artifacts:
    - Stops all running llm-dash and backend engine processes
    - Deletes src/LLMServer/.venv
    - Deletes src/llama.cpp, src/unsloth, src/strata, src/basalt (plus legacy koboldcpp/ollama)
    - Deletes downloaded binaries in bin/ (preserving bin/llmCode.desktop.in and bin/llmCode.svg)
    - Deletes config/ and logs/
    - Optionally deletes all downloaded models in models/ (when chosen interactively or remove_models=True)
    """
    root = repo_root or REPO_ROOT
    print("\n=== llmCode Uninstaller (--uninstall) ===")
    print("This will permanently remove:")
    print(f"  - Virtualenv & CLI agents : {root / 'src' / 'LLMServer' / '.venv'}")
    print(f"  - Engine sources & builds : {root / 'src' / 'llama.cpp'}, unsloth, strata, basalt")
    print(f"  - Prebuilt binaries/venvs : {root / 'bin' / '*'} (including mlx-venv & unsloth-venv)")
    print(f"  - Config & Logs           : {root / 'config'}, {root / 'logs'}")
    print(f"  - Downloaded models (opt) : {root / 'models'} (GGUF & MLX)")

    if non_interactive:
        delete_models = bool(remove_models)
    elif remove_models:
        ans = _prompt_choice(
            "\nConfirm FULL uninstall of all llmCode components AND models/? (y/n)",
            ['y', 'yes', 'n', 'no'],
            default='n',
            non_interactive=False,
        )
        if ans not in ('y', 'yes'):
            print("Uninstall cancelled.")
            return False
        delete_models = True
    else:
        print("\nUninstall options:")
        print("  [1] Standard uninstall (keep models/)")
        print("  [2] Full uninstall (remove everything including models/)")
        print("  [n] Cancel")
        ans = _prompt_choice(
            "\nSelect uninstall option (1/2/n)",
            ['1', '2', 'n', 'no'],
            default='n',
            non_interactive=False,
        )
        if ans in ('n', 'no'):
            print("Uninstall cancelled.")
            return False
        delete_models = (ans == '2')

    if root == REPO_ROOT:
        stop_all_services()

    # 0. Clean up llmCode-managed harness configs without breaking user cloud CLIs (C2/C3).
    # config_dir is passed explicitly so first-touch revert state (harness_state.json) is found
    # even when the repo has moved; failures are logged, never silently swallowed.
    try:
        from src.common.harness_config import cleanup_agent_configs
        cleaned = cleanup_agent_configs(
            venv_dir=root / 'src' / 'LLMServer' / '.venv',
            config_dir=root / 'config',
        )
        if cleaned:
            print(f"Reverted/removed harness config entries: {', '.join(cleaned)}")
    except Exception as exc:
        print(f"WARNING: harness config cleanup failed during uninstall: {exc}", file=sys.stderr)

    # 1. Remove virtualenv and engine source directories (including legacy koboldcpp/ollama for clean upgrades)
    dirs_to_remove = [
        root / 'src' / 'LLMServer' / '.venv',
        root / 'src' / 'llama.cpp',
        root / 'src' / 'unsloth',
        root / 'src' / 'strata',
        root / 'src' / 'basalt',
        root / 'src' / 'koboldcpp',
        root / 'src' / 'ollama',
        root / 'bin' / 'windows',
        root / 'bin' / 'linux',
        root / 'bin' / 'macos',
        root / 'bin' / 'ollama_dist',
        root / 'config',
        root / 'logs',
    ]
    if delete_models:
        dirs_to_remove.append(root / 'models')

    locked_paths: List[Path] = []
    for d in dirs_to_remove:
        if d.exists():
            print(f"Removing {d} ...")
            locked_paths.extend(_remove_tree_readonly(d))

    # 2. Remove standalone binaries and generated llmCode.desktop inside bin/, keeping template/icon assets
    bin_dir = root / 'bin'
    if bin_dir.is_dir():
        for item in bin_dir.iterdir():
            if item.name not in ('llmCode.desktop.in', 'llmCode.svg'):
                if item.is_dir() and not item.is_symlink():
                    locked_paths.extend(_remove_tree_readonly(item))
                else:
                    try:
                        item.unlink(missing_ok=True)
                    except PermissionError:
                        try:
                            os.chmod(item, stat.S_IWRITE)
                            item.unlink(missing_ok=True)
                        except OSError:
                            locked_paths.append(str(item))
                    except OSError:
                        locked_paths.append(str(item))

    # Recreate empty models, config, logs folders so repo structure stays clean
    for empty_d in (root / 'models', root / 'config', root / 'logs'):
        empty_d.mkdir(parents=True, exist_ok=True)

    locked_unique = sorted(set(locked_paths))
    if locked_unique:
        # WHY fail loudly: a half-removed tree leaves running engines and stale DLLs behind, so the
        # caller must see a non-zero exit instead of a success message.
        print("\nWARNING: these paths could not be removed (locked or read-only):", file=sys.stderr)
        for path in locked_unique[:20]:
            print(f"  - {path}", file=sys.stderr)
        if len(locked_unique) > 20:
            print(f"  ... and {len(locked_unique) - 20} more", file=sys.stderr)
        return False

    if delete_models:
        print("llmCode completely uninstalled (including models/).")
    else:
        print("llmCode uninstalled (models/ preserved).")
    return True


def main(
    non_interactive: bool = False,
    uninstall: bool = False,
    remove_models: bool = False,
    engines: Optional[List[str]] = None,
):
    if uninstall:
        # Propagate the uninstaller's return code so __main__ can exit non-zero on failure.
        return uninstall_all(non_interactive=non_interactive, remove_models=remove_models)

    # 1. Scan hardware and available packages upfront and write config/hardware.json
    hw = scan_and_save_hardware()
    print_hardware_and_package_report(hw)

    accel = hw['gpu']['acceleration']
    requested_engines = {e.strip().lower() for e in (engines or []) if e.strip()}

    # 2. Prompt per engine
    llama_bin = get_llama_server_binary()
    llama_note = f" [Already present at {llama_bin}]" if llama_bin.is_file() else " [Not installed]"
    print(f"\nBackend Engine: llama.cpp{llama_note}")
    print("  [1] Compile from source in src/llama.cpp (auto-tuned via config/hardware.json)")
    print("  [2] Download prebuilt binary into bin/")
    print("  [3] Skip (keep current)")
    llama_default = '3' if llama_bin.is_file() else '1'
    if non_interactive and requested_engines and 'llama.cpp' not in requested_engines and 'llamacpp' not in requested_engines:
        llama_choice = '3'
    else:
        llama_choice = _prompt_choice(
            "Choose action for llama.cpp (1/2/3)",
            ['1', '2', '3'],
            default=llama_default,
            non_interactive=non_interactive,
        )

    unsloth_choice = '2'
    if is_unsloth_supported(hw):
        unsloth_cli = get_unsloth_cli()
        u_note = f" [Already present at {unsloth_cli}]" if unsloth_cli.is_file() else " [Not installed]"
        print(f"\nBackend Engine: unsloth (Unsloth Studio · GGUF + OpenAI/Anthropic API){u_note}")
        print("  [1] Install / upgrade Unsloth Studio in isolated bin/<plat>/unsloth-studio")
        print("  [2] Skip (opt-in)")
        if non_interactive and 'unsloth' in requested_engines:
            unsloth_choice = '1'
        else:
            unsloth_choice = _prompt_choice(
                "Choose action for unsloth (1/2)",
                ['1', '2'],
                default='2',
                non_interactive=non_interactive,
            )

    strata_srv = get_strata_server_script()
    strata_bin = get_strata_binary()
    s_ready = strata_srv.is_file() and strata_bin.is_file()
    s_note = f" [Already present at {strata_bin}]" if s_ready else " [Not installed]"
    print(f"\nBackend Engine: strata (GGUF MoE tiering source build){s_note}")
    print("  [1] Build / upgrade from source in src/strata")
    print("  [2] Skip (opt-in)")
    if non_interactive and 'strata' in requested_engines:
        strata_choice = '1'
    else:
        strata_choice = _prompt_choice(
            "Choose action for strata (1/2)",
            ['1', '2'],
            default='2',
            non_interactive=non_interactive,
        )

    basalt_choice = '2'
    if is_basalt_supported(hw):
        basalt_bin = get_basalt_binary()
        b_note = f" [Already present at {basalt_bin}]" if basalt_bin.is_file() else " [Not installed]"
        print(f"\nBackend Engine: basalt (.basalt packs, NVIDIA CUDA source build){b_note}")
        print("  [1] Build / upgrade from source in src/basalt")
        print("  [2] Skip (opt-in)")
        if non_interactive and 'basalt' in requested_engines:
            basalt_choice = '1'
        else:
            basalt_choice = _prompt_choice(
                "Choose action for basalt (1/2)",
                ['1', '2'],
                default='2',
                non_interactive=non_interactive,
            )

    needs_llama_src = llama_choice == '1'
    needs_unsloth_src = unsloth_choice == '1'
    needs_strata_src = strata_choice == '1'
    needs_basalt_src = basalt_choice == '1'

    # 3. Verify build requirements for selected source compilations & ask permission to auto-install
    reqs = inspect_requirements(
        needs_llama_src,
        needs_unsloth_src=needs_unsloth_src,
        needs_strata_src=needs_strata_src,
        needs_basalt_src=needs_basalt_src,
        accel=accel,
    )
    can_compile = verify_and_install_requirements(reqs, non_interactive=non_interactive)

    # 4. Execute engine compilation or download
    failed_engines: List[str] = []
    if llama_choice == '1':
        if can_compile:
            ok = compile_llama_cpp(accel)
            if not ok:
                print("Falling back to prebuilt llama.cpp binary...")
                ok = download_prebuilt_llama_cpp(accel)
        else:
            print("Skipping llama.cpp source build due to missing compilers; downloading prebuilt binary...")
            ok = download_prebuilt_llama_cpp(accel)
        if not ok:
            failed_engines.append('llama.cpp')
    elif llama_choice == '2':
        if not download_prebuilt_llama_cpp(accel):
            failed_engines.append('llama.cpp')

    if unsloth_choice == '1':
        if not install_unsloth_source(hw, upgrade=get_unsloth_cli().is_file()):
            failed_engines.append('unsloth')

    if strata_choice == '1':
        if not (can_compile and build_strata_source(hw, upgrade=get_strata_dir().is_dir())):
            failed_engines.append('strata')

    if basalt_choice == '1':
        if not (can_compile and build_basalt_source(hw, upgrade=get_basalt_dir().is_dir())):
            failed_engines.append('basalt')

    if is_apple_silicon():
        mlx_py = get_mlx_python()
        mlx_note = f" [Already present at {mlx_py}]" if mlx_py.is_file() else " [Not installed]"
        print(f"\nBackend Engine: mlx (mlx-lm, Apple Silicon){mlx_note}")
        print("  [1] Install / upgrade mlx-lm in isolated bin/macos/mlx-venv")
        print("  [2] Skip (keep current)")
        mlx_default = '2' if mlx_py.is_file() else '1'
        mlx_choice = _prompt_choice(
            "Choose action for mlx (1/2)",
            ['1', '2'],
            default=mlx_default,
            non_interactive=non_interactive,
        )
        if mlx_choice == '1':
            if not install_mlx_lm(upgrade=mlx_py.is_file()):
                failed_engines.append('mlx')

    # 5. Install CLI coding agents (OpenCode, Claude Code & Codex) inside llm-dash .venv
    venv_py = REPO_ROOT / 'src' / 'LLMServer' / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python3')
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    selected_agents = install_cli_agents(py_exe, non_interactive=non_interactive)

    # 5.5. Configure Model Context Protocol (MCP) servers across selected harnesses
    setup_mcp_servers(non_interactive=non_interactive)

    # 6.5. Deploy OpenCode orchestrator skill when selected
    if 'opencode' in selected_agents:
        setup_opencode_orchestrator()

    # 6.6. Configure selected Claude Code and Codex profiles
    setup_agent_configs(non_interactive=non_interactive)

    # 7. Render desktop entry template with absolute paths
    render_desktop_entry()

    # 8. Sync all resolved paths & hardware-tuned defaults into config/config.json
    cfg = sync_config(apply_hardware_defaults=True)
    print("\n=== Configuration Database Updated (config/config.json & config/hardware.json) ===")
    print(f"  Hardware Profile : {HARDWARE_FILE}")
    print(f"  llama.cpp        : {cfg['binaries']['llama_cpp']} (ready={cfg['binaries']['llama_cpp_exists']})")
    print(f"  unsloth          : {cfg['binaries'].get('unsloth_cli', cfg['binaries'].get('unsloth_python', ''))} (ready={cfg['binaries']['unsloth_exists']})")
    print(f"  strata           : {cfg['binaries']['strata']} (ready={cfg['binaries']['strata_exists']})")
    print(f"  basalt           : {cfg['binaries']['basalt']} (ready={cfg['binaries']['basalt_exists']})")
    if is_apple_silicon() or cfg['binaries'].get('mlx_exists'):
        print(f"  mlx (mlx-lm)     : {cfg['binaries']['mlx_python']} (ready={cfg['binaries']['mlx_exists']})")
    for name in ('opencode', 'claude', 'codex'):
        print(f"  {name + ' (.venv)':<17}: {cfg['agents'].get(name) or 'not installed'}")

    if failed_engines:
        print(f"\n[ERROR] Selected backend engine(s) failed to install: {', '.join(failed_engines)}")
        return False
    return True


if __name__ == '__main__':
    non_int = '--non-interactive' in sys.argv or '-y' in sys.argv or '--yes' in sys.argv
    uninst = '--uninstall' in sys.argv
    rm_models = '--full' in sys.argv or '--remove-models' in sys.argv
    eng_list: List[str] = []
    for idx, arg in enumerate(sys.argv[1:], start=1):
        if arg.startswith('--engines='):
            eng_list.extend(arg.split('=', 1)[1].split(','))
        elif arg == '--engines' and idx + 1 < len(sys.argv):
            eng_list.extend(sys.argv[idx + 1].split(','))
    sys.exit(0 if main(non_interactive=non_int, uninstall=uninst, remove_models=rm_models, engines=eng_list or None) is not False else 1)
