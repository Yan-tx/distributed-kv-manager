"""Avoid repeating a large list-to-int32 conversion in vLLM 0.26 uni mode."""
import numpy as np
from .token_prefix import same_prefix


class _WriteView(np.ndarray):
    """Use the validated int32 row only for the exact prompt assigned by vLLM."""
    def __setitem__(self, index, value):
        if value is getattr(self, 'ids', None) and value is not None:
            value = self.packed
        super().__setitem__(index, value)


class PromptRows:
    def __init__(self, batch):
        self.batch = batch
        self.original = batch.add_request
        self.approved = self.saved = None
        self.allowed = {}
        self.stats = dict(saved=0, hits=0)
        batch.add_request = self.add

    def clear(self):
        self.saved = self.approved = None
        self.allowed.clear()

    def add(self, request):
        ids = request.prompt_token_ids
        buf = self.batch.token_ids_cpu
        if (ids is None or (self.approved is not ids and self.allowed.pop(id(ids), None) is not ids)
                or type(buf) is not np.ndarray
                or buf.dtype != np.int32 or buf.ndim != 2 or len(ids) > buf.shape[1]):
            return self.original(request)
        self.approved = None
        # Never change the list passed to logits processors, the scheduler
        # or the sampler. Only the CPU destination sees a typed array.
        packed = None
        if self.saved is not None:
            prev, row = self.saved
            cut = min(len(prev),len(ids))-1024
            if len(prev) == len(ids) and prev[-1024:] == ids[-1024:] and prev == ids:
                packed = row
            elif cut >= 4096 and same_prefix(prev, ids, cut):
                packed = np.empty(len(ids), dtype=np.int32)
                packed[:cut] = row[:cut]
                packed[cut:] = ids[cut:]
                # A fresh MessagePack frame may own different integer
                # objects for the same prefix. Refresh both private copies
                # together after exact comparison. This hint cannot accept
                # any new token, even when all object identities change.
                if prev[0] is not ids[0] or prev[cut//2] is not ids[cut//2]:
                    self.saved = ids.copy(), packed.copy()
        if packed is not None:
            view = buf.view(_WriteView)
            view.ids, view.packed = ids, packed
            self.batch.token_ids_cpu = view
            try:
                result = self.original(request)
                self.stats['hits'] += 1
                return result
            finally:
                self.batch.token_ids_cpu = buf
        result = self.original(request)
        # Reuse the stock conversion. Both snapshots are independent of
        # future mutations of the request and the batch's pinned CPU buffer.
        self.saved = ids.copy(), buf[result, :len(ids)].copy()
        self.stats['saved'] += 1
        return result
