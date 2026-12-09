# -*- coding: utf-8 -*-
"""
Standalone OpenAI-compatible FastAPI + Uvicorn server for Unsloth (`FastLanguageModel`).
Executed strictly inside `bin/<platform>/unsloth-venv` with zero imports from `src/LLMServer/.venv`.
"""
import argparse
import hmac
import ipaddress
import json
import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn


def _is_loopback_host(host: str) -> bool:
    """Returns True when host is a loopback address."""
    h = (host or '').strip().lower()
    if h == 'localhost':
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _resolve_dtype(dtype_name: str, torch_mod: Any) -> Any:
    """Maps CLI dtype string to torch dtype or None for auto."""
    val = (dtype_name or 'auto').strip().lower()
    if val == 'bfloat16':
        return torch_mod.bfloat16
    if val == 'float16':
        return torch_mod.float16
    return None


def _extract_stop_sequences(stop_val: Any) -> List[str]:
    """Normalizes OpenAI `stop` string or list into a list of non-empty strings."""
    if isinstance(stop_val, str) and stop_val:
        return [stop_val]
    if isinstance(stop_val, list):
        return [str(s) for s in stop_val if isinstance(s, str) and s]
    return []


def _truncate_at_stop(text: str, stop_seqs: List[str]) -> tuple[str, str]:
    """Trims generated text at earliest stop sequence, returning (text, finish_reason)."""
    earliest_idx: Optional[int] = None
    for seq in stop_seqs:
        idx = text.find(seq)
        if idx != -1 and (earliest_idx is None or idx < earliest_idx):
            earliest_idx = idx
    if earliest_idx is not None:
        return text[:earliest_idx], 'stop'
    return text, 'stop'


def _format_prompt(tokenizer: Any, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> str:
    """Formats OpenAI chat messages (and optional tools) via tokenizer chat template with safe fallback."""
    kwargs: Dict[str, Any] = {
        'tokenize': False,
        'add_generation_prompt': True,
    }
    if tools:
        kwargs['tools'] = tools
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        # Tokenizer chat template may not accept `tools` kwarg; retry without it
        kwargs.pop('tools', None)
        try:
            return tokenizer.apply_chat_template(messages, **kwargs)
        except Exception:
            pass
    except Exception:
        pass

    lines = []
    for m in messages:
        role = m.get('role', 'user')
        content = m.get('content', '')
        if isinstance(content, list):
            parts = [p.get('text', '') for p in content if isinstance(p, dict) and p.get('type') == 'text']
            content = '\n'.join(parts)
        lines.append(f"{role}: {content}")
    lines.append("assistant:")
    return '\n'.join(lines)


def create_app(cfg: argparse.Namespace) -> FastAPI:
    """Builds the FastAPI app and manages Unsloth model lifecycle."""
    state: Dict[str, Any] = {
        'model': None,
        'tokenizer': None,
        'torch': None,
        'lock': threading.Lock(),
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        import torch
        from unsloth import FastLanguageModel

        dtype_obj = _resolve_dtype(cfg.dtype, torch)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg.model,
            max_seq_length=cfg.max_seq_length,
            dtype=dtype_obj,
            load_in_4bit=cfg.load_in_4bit,
            trust_remote_code=cfg.trust_remote_code,
        )
        FastLanguageModel.for_inference(model)
        state['model'] = model
        state['tokenizer'] = tokenizer
        state['torch'] = torch
        yield
        state['model'] = None
        state['tokenizer'] = None

    app = FastAPI(title='llmCode Unsloth Server', lifespan=lifespan)

    def _require_auth(request: Request) -> None:
        expected = os.environ.get('LLMCODE_ENGINE_KEY', '')
        if not expected:
            return
        auth_hdr = request.headers.get('authorization', '')
        token = auth_hdr[7:].strip() if auth_hdr.lower().startswith('bearer ') else ''
        if not token or not hmac.compare_digest(token, expected):
            raise HTTPException(status_code=401, detail='Unauthorized')

    @app.get('/health')
    async def health() -> Dict[str, Any]:
        return {
            'status': 'ok' if state['model'] is not None else 'loading',
            'model': cfg.alias,
        }

    @app.get('/v1/models', dependencies=[Depends(_require_auth)])
    async def list_models() -> Dict[str, Any]:
        return {
            'object': 'list',
            'data': [
                {
                    'id': cfg.alias,
                    'object': 'model',
                    'created': int(time.time()),
                    'owned_by': 'unsloth',
                    'upstream_model': cfg.model,
                }
            ],
        }

    @app.post('/v1/chat/completions', dependencies=[Depends(_require_auth)])
    async def chat_completions(request: Request) -> Any:
        model = state.get('model')
        tokenizer = state.get('tokenizer')
        torch_mod = state.get('torch')
        if model is None or tokenizer is None or torch_mod is None:
            raise HTTPException(status_code=503, detail='Model is still loading')

        body = await request.json()
        messages = body.get('messages') or []
        if not isinstance(messages, list) or not messages:
            raise HTTPException(status_code=400, detail='messages must be a non-empty list')

        tools = body.get('tools') if isinstance(body.get('tools'), list) else None
        stream = bool(body.get('stream', False))
        temperature = float(body.get('temperature', 0.7))
        top_p = float(body.get('top_p', 0.95))
        max_new_tokens = int(body.get('max_tokens') or cfg.max_tokens)
        stop_seqs = _extract_stop_sequences(body.get('stop'))

        prompt = _format_prompt(tokenizer, messages, tools=tools)
        inputs = tokenizer([prompt], return_tensors='pt')
        device = getattr(model, 'device', None)
        if device is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_tokens = int(inputs['input_ids'].shape[-1])

        gen_kwargs: Dict[str, Any] = {
            **inputs,
            'max_new_tokens': max_new_tokens,
            'use_cache': True,
            'do_sample': temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs['temperature'] = max(temperature, 1e-5)
            gen_kwargs['top_p'] = top_p
        if getattr(tokenizer, 'pad_token_id', None) is None and getattr(tokenizer, 'eos_token_id', None) is not None:
            gen_kwargs['pad_token_id'] = tokenizer.eos_token_id

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if stream:
            from transformers import TextIteratorStreamer

            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            gen_kwargs['streamer'] = streamer

            def _run_gen() -> None:
                with state['lock']:
                    with torch_mod.inference_mode():
                        model.generate(**gen_kwargs)

            thread = threading.Thread(target=_run_gen, daemon=True)
            thread.start()

            def _sse_iter():
                accumulated = ''
                for chunk_text in streamer:
                    if not chunk_text:
                        continue
                    accumulated += chunk_text
                    if stop_seqs and any(s in accumulated for s in stop_seqs):
                        break
                    payload = {
                        'id': completion_id,
                        'object': 'chat.completion.chunk',
                        'created': created,
                        'model': cfg.alias,
                        'choices': [{'index': 0, 'delta': {'content': chunk_text}, 'finish_reason': None}],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                end_payload = {
                    'id': completion_id,
                    'object': 'chat.completion.chunk',
                    'created': created,
                    'model': cfg.alias,
                    'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}],
                }
                yield f"data: {json.dumps(end_payload)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_sse_iter(), media_type='text/event-stream')

        with state['lock']:
            with torch_mod.inference_mode():
                output_ids = model.generate(**gen_kwargs)

        new_ids = output_ids[0][prompt_tokens:]
        completion_tokens = int(new_ids.shape[-1])
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        finish_reason = 'length' if completion_tokens >= max_new_tokens else 'stop'
        if stop_seqs:
            text, finish_reason = _truncate_at_stop(text, stop_seqs)

        return JSONResponse({
            'id': completion_id,
            'object': 'chat.completion',
            'created': created,
            'model': cfg.alias,
            'choices': [
                {
                    'index': 0,
                    'message': {'role': 'assistant', 'content': text},
                    'finish_reason': finish_reason,
                }
            ],
            'usage': {
                'prompt_tokens': prompt_tokens,
                'completion_tokens': completion_tokens,
                'total_tokens': prompt_tokens + completion_tokens,
            },
        })

    return app


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parses CLI flags for the standalone Unsloth server."""
    parser = argparse.ArgumentParser(description='llmCode Unsloth OpenAI Server')
    parser.add_argument('--model', required=True, help='Local HF directory or repo ID')
    parser.add_argument('--alias', default='unsloth', help='Served model alias')
    parser.add_argument('--host', default='127.0.0.1', help='Bind host (loopback enforced)')
    parser.add_argument('--port', type=int, default=8080, help='Bind port')
    parser.add_argument('--max-seq-length', type=int, default=8192, help='Maximum sequence length')
    parser.add_argument('--load-in-4bit', dest='load_in_4bit', action='store_true', default=True)
    parser.add_argument('--no-load-in-4bit', dest='load_in_4bit', action='store_false')
    parser.add_argument('--dtype', default='auto', choices=['auto', 'bfloat16', 'float16'])
    parser.add_argument('--max-tokens', type=int, default=4096, help='Default max completion tokens')
    parser.add_argument('--trust-remote-code', action='store_true', default=False)
    parser.add_argument('--allow-non-loopback', action='store_true', default=False)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if not _is_loopback_host(args.host) and not args.allow_non_loopback:
        print(f"Refusing non-loopback bind '{args.host}' without --allow-non-loopback", file=sys.stderr)
        return 2
    app = create_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level='info')
    return 0


if __name__ == '__main__':
    sys.exit(main())
