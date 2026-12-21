# -*- coding: utf-8 -*-
"""
Shared DFlash-family (DSpark / DFlash / DFlash2 / LiliCorr) GGUF draft sidecar
detection and speculative decoding mode resolution for llama.cpp.
"""
import struct
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

DFLASH_FAMILY_SPEC_TYPES: Tuple[str, ...] = (
    'draft-dspark',
    'draft-dflash',
    'draft-dflash2',
    'draft-lilicorr',
)

_GGUF_SCALAR_SIZES = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
}


def is_dflash_sidecar_name(name: str) -> bool:
    """Identifies dspark-*.gguf and dflash-*.gguf draft sidecars so they are paired rather than launched standalone."""
    low = (name or '').lower()
    return low.endswith('.gguf') and (low.startswith('dspark-') or low.startswith('dflash-'))


def _read_dflash_gguf_hints(path: Path) -> Dict[str, Any]:
    """Reads only DFlash-relevant GGUF KV keys from header without loading tensor weights."""
    hints: Dict[str, Any] = {}
    try:
        with open(path, 'rb') as f:
            if f.read(4) != b'GGUF':
                return hints
            ver_b = f.read(4)
            if len(ver_b) < 4 or struct.unpack('<I', ver_b)[0] not in (2, 3):
                return hints
            counts = f.read(16)
            if len(counts) < 16:
                return hints
            _n_tensors, n_kv = struct.unpack('<QQ', counts)
            for _ in range(min(n_kv, 128)):
                klen_b = f.read(8)
                if len(klen_b) < 8:
                    break
                klen = struct.unpack('<Q', klen_b)[0]
                if klen > 1024:
                    break
                key = f.read(klen).decode('utf-8', errors='ignore')
                vtype_b = f.read(4)
                if len(vtype_b) < 4:
                    break
                vtype = struct.unpack('<I', vtype_b)[0]
                if vtype in (4, 5):
                    vb = f.read(4)
                    if len(vb) < 4:
                        break
                    val = struct.unpack('<I' if vtype == 4 else '<i', vb)[0]
                    if key in ('dflash.selector_rank', 'dflash.selector_top_k', 'lilicorr.hidden_size'):
                        hints[key] = val
                elif vtype == 7:
                    vb = f.read(1)
                    if len(vb) < 1:
                        break
                    if key == 'dflash.has_markov_context':
                        hints[key] = bool(vb[0])
                elif vtype == 8:
                    slen_b = f.read(8)
                    if len(slen_b) < 8:
                        break
                    slen = struct.unpack('<Q', slen_b)[0]
                    if slen > 1024 * 1024:
                        break
                    f.seek(slen, 1)
                elif vtype == 9:
                    arr_hdr = f.read(12)
                    if len(arr_hdr) < 12:
                        break
                    etype, count = struct.unpack('<IQ', arr_hdr)
                    if etype == 8:
                        for _ in range(count):
                            slen_b = f.read(8)
                            if len(slen_b) < 8:
                                return hints
                            slen = struct.unpack('<Q', slen_b)[0]
                            f.seek(slen, 1)
                    elif etype in _GGUF_SCALAR_SIZES:
                        f.seek(_GGUF_SCALAR_SIZES[etype] * count, 1)
                    else:
                        break
                elif vtype in _GGUF_SCALAR_SIZES:
                    f.seek(_GGUF_SCALAR_SIZES[vtype], 1)
                else:
                    break
    except Exception:
        pass
    return hints


def detect_dflash_spec_type(sidecar_path: Path) -> str:
    """Infers the exact llama.cpp --spec-type for a DFlash-family draft sidecar so llama-server never rejects mismatches."""
    p = Path(sidecar_path)
    low = p.name.lower()
    hints = _read_dflash_gguf_hints(p) if p.is_file() else {}
    if hints.get('dflash.has_markov_context'):
        return 'draft-dspark'
    if (hints.get('dflash.selector_rank') or 0) > 0 or (hints.get('dflash.selector_top_k') or 0) > 0:
        return 'draft-dflash2'
    if (hints.get('lilicorr.hidden_size') or 0) > 0:
        return 'draft-lilicorr'
    if low.startswith('dspark-'):
        return 'draft-dspark'
    return 'draft-dflash'


def find_sibling_dflash_draft(model_path: Path) -> Optional[Dict[str, Any]]:
    """Finds a sibling dspark-*.gguf or dflash-*.gguf sidecar in model_path's folder (dspark outranks dflash, matching llama.cpp)."""
    try:
        resolved = Path(model_path).resolve()
        parent = resolved.parent
        if not parent.is_dir():
            return None
        matches = [
            cand for cand in sorted(parent.glob('*.gguf'))
            if cand.is_file() and is_dflash_sidecar_name(cand.name) and cand.resolve() != resolved
        ]
        if not matches:
            return None
        # Match llama.cpp common/arg.cpp precedence: dspark outranks dflash when both exist.
        matches.sort(key=lambda c: (0 if c.name.lower().startswith('dspark-') else 1, c.name.lower()))
        cand = matches[0]
        st = cand.stat()
        return {
            'path': str(cand),
            'name': cand.name,
            'size_gb': round(st.st_size / 1e9, 2),
            'size_bytes': st.st_size,
            'spec_type': detect_dflash_spec_type(cand),
        }
    except Exception:
        return None


def resolve_dflash_spec_type(requested_mode: str, sidecar: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """
    Resolves the concrete --spec-type for a discovered DFlash-family sidecar.
    Returns (spec_type, info_notice) and auto-aligns incompatible explicit selections (e.g., draft-dspark on a DFlash2 file)
    so llama-server does not abort on variant mismatch.
    """
    name = str(sidecar.get('name', ''))
    detected = sidecar.get('spec_type') or (
        'draft-dflash' if name.lower().startswith('dflash-') else 'draft-dspark'
    )
    if requested_mode == 'auto':
        return detected, None
    if requested_mode == 'draft-dflash':
        # llama.cpp's draft-dflash accepts and auto-dispatches every DFlash-family variant.
        return 'draft-dflash', None
    if requested_mode != detected:
        notice = (
            f"Draft sidecar {name} is {detected} (not {requested_mode}); "
            f"using --spec-type {detected}."
        )
        return detected, notice
    return requested_mode, None
