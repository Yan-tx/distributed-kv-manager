"""Plain long token completions in a single, private vLLM API process.

Only cache a validated primitive prefix. All comparisons are on the actual
current list, including immediately before the stock MessagePack encoder.
"""
import asyncio
from contextvars import ContextVar
from functools import wraps
import os

import msgspec

from . import token_scan

enabled = os.getenv('DKV_PREFIX_INPUT', '1') == '1'
paced = os.getenv('DKV_INPUT_WINDOW', '1') == '1'
head = None
ticket = ContextVar('dkv_dispatch_ticket', default=None)
counters = dict(wire=0, max=0, window=0)


class TokenHead:
    def __init__(self, ids, n):
        # Only immutable, exact positive or zero int32 objects. No caller
        # receives or mutates the private copy.
        if type(ids) is not list or not 8192 <= n <= min(len(ids),262144):
            raise ValueError('invalid prefix length')
        self.ids = ids[:n]
        top = token_scan._module.max_id(self.ids)
        if top is None:
            raise ValueError('invalid token prefix')
        self.high = top
        self.n = n
        self.payload = msgspec.msgpack.encode(self.ids)[3 if n < 65536 else 5:]

    def checked_tail(self, ids):
        if type(ids) is not list or not self.n <= len(ids) <= min(262144,self.n+4096):
            return None
        if token_scan.prefix(ids, self.ids, self.n) is not True:
            return None
        return ids[self.n:]

    def maximum(self, ids):
        tail = self.checked_tail(ids)
        if tail is not None:
            value = token_scan._module.max_id(tail)
            if value is not None:
                return max(self.high, value)
        return None

    def packed(self, ids):
        tail = self.checked_tail(ids)
        if tail is None or not token_scan._module.valid_ids(tail):
            return None
        count = len(ids)
        prefix = (b'\xdc'+count.to_bytes(2,'big') if count<65536
                  else b'\xdd'+count.to_bytes(4,'big'))
        n = len(tail)
        rest = msgspec.msgpack.encode(tail)[1 if n<16 else 3:]
        return msgspec.Raw(b''.join((prefix,self.payload,rest)))


def remember(ids, count):
    global head
    if enabled and token_scan._module is not None and count >= 8192:
        head = TokenHead(ids, count)


def maximum(ids):
    if enabled and head is not None and token_scan._module is not None:
        value = head.maximum(ids)
        if value is not None:
            counters['max'] += 1
            return value
    return None


class Window:
    """Let an earlier plain request reach engine submission before a large
    ready batch takes over the event loop. Never hold a slot for generation."""
    def __init__(self):
        self.slots = asyncio.Semaphore(2)

    async def enter(self):
        if ticket.get() is not None:
            return
        await self.slots.acquire()
        def release():
            if not timer.cancelled():
                timer.cancel()
                self.slots.release()
        timer = asyncio.get_running_loop().call_later(.025, release)
        ticket.set(release)
        counters['window'] += 1


def leave():
    release = ticket.get()
    if release is not None:
        release()


def install(active):
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.serial_utils import MsgpackEncoder
    from .prompt_frame import plain
    original = MsgpackEncoder.encode
    if getattr(original, '_dkv_prefix', False):
        return

    @wraps(original)
    def encode(self, obj):
        if type(obj) is EngineCoreRequest and active.get():
            leave()
            if (enabled and head is not None and token_scan._module is not None
                    and type(self) is MsgpackEncoder and self.oob_tensor_consumer is None
                    and plain(obj)):
                raw = head.packed(obj.prompt_token_ids)
                if raw is not None:
                    # Never replace IDs in an in-flight or caller-owned request.
                    obj = msgspec.structs.replace(obj, prompt_token_ids=raw)
                    counters['wire'] += 1
                    n = counters['wire']
                    if not n & (n-1):
                        print('DKV exact input', n, counters, flush=True)
        return original(self, obj)
    encode._dkv_prefix = True
    MsgpackEncoder.encode = encode
