"""Bounded copy-before-reuse for vLLM 0.26 Qwen2 packed NHD pages."""
import torch
from .arena import CudaView

LAYER_BYTES = 32768
PAGE_BYTES = 28 * LAYER_BYTES


class Capture:
    def __init__(self, fence, ready, host):
        self.fence, self.ready, self.host = fence, ready, host

    def result(self):
        self.ready.synchronize()
        return [memoryview(row.numpy()).cast("B") for row in self.host]


class CudaPages:
    def __init__(self, lease, layers):
        self.capacity = next(iter(layers.values())).shape[0]
        if len(layers) != 28 or set(lease.ptrs) != set(layers):
            raise ValueError("expected 28 independent KV layers")
        base = lease.base.value
        for pos, name in enumerate(sorted(layers)):
            layer = layers[name]
            if (layer.dtype != torch.bfloat16 or layer.device != torch.device("cuda:0")
                    or layer.shape != (self.capacity, 4, 16, 256)
                    or layer.stride() != (16384, 256, 1024, 1)
                    or layer.data_ptr() != lease.ptrs[name]
                    or layer.data_ptr() != base + pos * self.capacity * LAYER_BYTES):
                raise ValueError("unsupported arena geometry or layout")
        view = CudaView(base, self.capacity * PAGE_BYTES)
        raw = torch.as_tensor(view, device="cuda:0")
        if raw.data_ptr() != base or raw.dtype != torch.int8:
            raise ValueError("arena alias required")
        self.pages = raw.view(28, self.capacity, LAYER_BYTES).transpose(0, 1)
        self.capture = torch.cuda.Stream(device=0)
        self.dma = torch.cuda.Stream(device=0)
        self.produced = None

    def produced_on_current_stream(self):
        self.produced = torch.cuda.current_stream().record_event()

    @staticmethod
    def _ids(indices):
        return torch.tensor(indices, dtype=torch.long, device="cpu",
                            pin_memory=True).to("cuda:0", non_blocking=True)

    @torch.inference_mode()
    def freeze(self, slots):
        # The model waits for the private device snapshot only. Neither the
        # PCIe copy nor filesystem publication is on that dependency chain.
        with torch.cuda.device(0), torch.cuda.stream(self.capture):
            if self.produced is not None:
                self.capture.wait_event(self.produced)
            frozen = self.pages[self._ids(slots)]
            fence = self.capture.record_event()
        with torch.cuda.stream(self.dma):
            self.dma.wait_event(fence)
            host = torch.empty(frozen.shape, dtype=frozen.dtype, device="cpu", pin_memory=True)
            host.copy_(frozen, non_blocking=True)
            frozen.record_stream(self.dma)
            ready = self.dma.record_event()
        return Capture(fence, ready, host)

    @staticmethod
    def staging(rows):
        # The allocator tracks outstanding H2D copies for pinned tensors.
        # Readers fill disjoint rows before any transfer is submitted.
        buf = torch.empty((rows, 28, LAYER_BYTES), dtype=torch.int8,
                          device="cpu", pin_memory=True)
        data = memoryview(buf.numpy()).cast("B")
        return buf, [data[i*PAGE_BYTES:(i+1)*PAGE_BYTES] for i in range(rows)]

    @torch.inference_mode()
    def restore(self, gpu, host, *, staged=None):
        if gpu:
            dst, src = zip(*gpu)
            self.pages.index_copy_(0, self._ids(dst), self.pages[self._ids(src)])
        if host:
            dst, data = zip(*host)
            buf = staged
            if buf is None:
                buf, rows = self.staging(len(host))
                for row, page in zip(rows, data, strict=True):
                    row[:] = page
            elif buf.shape != (len(host), 28, LAYER_BYTES) or not buf.is_pinned():
                raise ValueError("invalid staged page buffer")
            self.pages.index_copy_(0, self._ids(dst), buf.to("cuda:0", non_blocking=True))

    @staticmethod
    def wait(fences):
        if fences:
            stream = torch.cuda.current_stream()
            for fence in set(fences):
                stream.wait_event(fence)

    def move(self, pairs, batch):
        from .resident import plan
        dst, src = zip(*pairs)
        # Each swap round is disjoint. Both sides must be gathered before
        # either side is written. Incoming and fanout phases are one-way.
        for phase, rows in enumerate(plan(src, dst, self.capacity)):
            span = max(1, batch // 2) if phase < 2 else batch
            for offset in range(0, len(rows), span):
                group = rows[offset:offset+span]
                copies = [(b, a) for a, b in group]
                if phase < 2:
                    copies.extend(group)
                self.restore(copies, [])
