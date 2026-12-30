"""Bound only the decoder's priming context in an isolated vLLM 0.26 server.

ByteLevel maps the sequence to bytes. After a complete nonempty UTF-8 suffix,
the next byte cannot complete a code point in an earlier part of the prompt.
Use the stock path for other decoders and ambiguous or special-token tails.
"""
from copy import copy
from . import completion_input, token_scan, prompt_dispatch


def priming_suffix(backend, ids, skip):
    from tokenizers.decoders import ByteLevel
    if (not skip or not isinstance(ids, list) or len(ids) < 4096
            or type(getattr(backend, 'decoder', None)) is not ByteLevel):
        return None
    tail = ids[-32:]
    text = backend.decode(tail, skip_special_tokens=True)
    # The suffix by itself must start at a character boundary and leave
    # no pending bytes. A replacement character is ambiguous, so abstain.
    if not text or '\ufffd' in text:
        return None
    return tail


class PromptJSON:
    """One exact canonical token array in an isolated API process.

    No response or request object is reused. Only safe primitive parameters
    of the plain text completion API can occur in the retained bytes.
    """
    fields = frozenset(('model', 'temperature', 'top_p', 'top_k', 'max_tokens',
                        'ignore_eos', 'stream', 'seed', 'n', 'echo'))

    def __init__(self):
        self.saved = None
        self.frame = None
        self.partial_hits = 0

    def decode(self, raw):
        import msgspec
        if self.saved is not None and self.saved[0] == raw:
            _, meta, ids = self.saved
            result = msgspec.json.decode(meta)
            result['prompt'] = ids.copy()
            return result
        if self.frame is not None and len(raw) <= 4 * 1024**2:
            prefix, suffix, count = self.frame
            # prefix includes the comma before the first uncached ID;
            # suffix starts at the closing bracket. Compare the whole
            # outside region so a changed parameter cannot use old metadata.
            if (0 < len(raw)-len(prefix)-len(suffix) <= 32768
                    and raw.startswith(prefix) and raw.endswith(suffix)):
                part = raw[len(prefix):-len(suffix)]
                try:
                    rest = msgspec.json.decode(b'['+part+b']')
                except (ValueError, OverflowError, msgspec.DecodeError):
                    rest = None
                if (type(rest) is list and rest and count+len(rest) <= 262144
                        and all(type(t) is int and 0 <= t < 2**31 for t in rest)
                        and msgspec.json.encode(rest)[1:-1] == part):
                    _, meta, ids = self.saved
                    result = msgspec.json.decode(meta)
                    result["prompt"] = ids[:count]
                    result["prompt"].extend(rest)
                    self.partial_hits += 1
                    return result
        result = msgspec.json.decode(raw)
        if type(result) is not dict or len(raw) > 4 * 1024**2:
            return result
        ids = result.get('prompt')
        if type(ids) is not list or not 4096 <= len(ids) <= 262144:
            return result
        meta = result.copy()
        del meta['prompt']
        for name, value in meta.items():
            if name == 'stream_options':
                if (type(value) is not dict or set(value) != {'include_usage'}
                        or type(value['include_usage']) is not bool):
                    return result
            elif name == 'model':
                if type(value) is not str or len(value) > 256:
                    return result
            elif name not in self.fields or type(value) not in (int, bool, float):
                return result
        # Exclude duplicate keys, non-canonical encodings, named users,
        # credentials, arbitrary extensions, adapters and cache salts.
        if (token_scan.valid_ids(ids)
                and msgspec.json.encode(result) == raw):
            self.saved = raw, msgspec.json.encode(meta), ids.copy()
            self.frame = None
            if len(ids) >= 8192:
                count = len(ids)-1024
                # A canonical integer array this large cannot occur in
                # any other permitted field. Retain one immutable frame.
                start = raw.find(b'"prompt":[')
                if start >= 0:
                    left = start + len(b'"prompt":[')
                    right = raw.index(b']',left)
                    stop = right-len(msgspec.json.encode(ids[count:]))+2
                    if stop > left and raw[stop-1:stop] == b',':
                        self.frame = raw[:stop], raw[right:], count
                        prompt_dispatch.remember(ids, count)
        return result


def install():
    import vllm
    import msgspec
    from starlette.requests import Request
    from vllm.v1.engine import detokenizer as mod
    if vllm.__version__ != '0.26.0' or not mod.USE_FAST_DETOKENIZER:
        raise RuntimeError('DKV streaming requires vLLM 0.26.0 with DecodeStream')
    if getattr(mod.FastIncrementalDetokenizer, '_dkv_suffix', False):
        return
    class TextStream(mod.FastIncrementalDetokenizer):
        _dkv_suffix = True

        def __init__(self, tokenizer, request):
            tail = priming_suffix(tokenizer._tokenizer, request.prompt_token_ids,
                                  request.sampling_params.skip_special_tokens)
            if tail is not None:
                # RequestState, the engine, metrics and echo keep every ID.
                request = copy(request)
                request.prompt_token_ids = tail
            super().__init__(tokenizer, request)
    mod.FastIncrementalDetokenizer = TextStream
    default_json = Request.json
    import os
    fast = PromptJSON() if os.getenv('DKV_PROMPT_PACK') == '1' else None

    if fast is not None:
        completion_input.install()

    window = (prompt_dispatch.Window() if fast is not None and token_scan._module is not None
              and os.getenv('DKV_TYPED_PROMPT','1') == '1' else None)

    async def read_json(req):
        # No bypass of FastAPI, pydantic validation or vLLM's prompt checks.
        if req.scope.get('dkv_text') and not hasattr(req, '_json'):
            raw = await req.body()
            if len(raw) >= 65536:
                try:
                    if fast is not None and completion_input.active.get() and not any(k in req.headers for k in (
                            'authorization', 'cookie', 'x-api-key')):
                        if (window is not None and prompt_dispatch.paced and fast.frame is not None
                                and len(raw) >= 262144 and raw.startswith(fast.frame[0])):
                            await window.enter()
                        req._json = fast.decode(raw)
                    else:
                        req._json = msgspec.json.decode(raw)
                except (ValueError, OverflowError, msgspec.DecodeError):
                    pass  # preserve Starlette's normal error response
        return await default_json(req)
    Request.json = read_json


class StreamContext:
    """Install only via the explicit --middleware option of this API process."""
    def __init__(self, app):
        self.app = app
        install()

    async def __call__(self, scope, receive, send):
        allowed = (scope['type'] == 'http' and scope['path'] == '/v1/completions'
                   and scope.get('method') == 'POST')
        if allowed:
            scope['dkv_text'] = True
            allowed = not any(name.lower() in (b'authorization', b'cookie', b'x-api-key')
                              for name, _ in scope.get('headers', ()))
        slot = prompt_dispatch.ticket.set(None)
        context = completion_input.active.set(allowed)
        try:
            return await self.app(scope, receive, send)
        finally:
            prompt_dispatch.leave()
            prompt_dispatch.ticket.reset(slot)
            completion_input.active.reset(context)
