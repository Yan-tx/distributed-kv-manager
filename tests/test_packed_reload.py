"""Run directly, without initializing vLLM or importing its connector."""
import importlib.util
from pathlib import Path
import unittest
import torch

root = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "packed_kv", root / "distributed_kv_manager/engine/v1/packed_kv.py")
kv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kv)


class ReloadTest(unittest.TestCase):
    def parity(self, device):
        for transposed in (True, False):
            for budget in (1, 3, 8, 100):
                for kind in (torch.float16, torch.bfloat16, torch.float32):
                    layer = torch.zeros((5, 2, 4, 6), dtype=kind, device=device)
                    if transposed:
                        layer = layer.transpose(1, 2).contiguous().transpose(1, 2)
                    original = layer.clone()
                    slots = torch.tensor([17, 0, 14, 10, 7, 8, 1, 3, 12, 4, 6])
                    if budget == 8:
                        slots = slots.to(device)
                    host = torch.arange(2 * 14 * 6).reshape(2, 14, 6).to(kind)
                    chunks = [(a, b, host[:, a:b]) for a, b in [(0, 2), (2, 9), (9, 11)]]
                    for a, b, x in chunks:
                        kv.inject(original, x.to(device), slots[a:b])
                    n = kv.inject_chunks(layer, chunks, slots, budget * 12 * host.element_size())
                    self.assertEqual(n, (11 + budget - 1) // budget)
                    self.assertTrue(torch.equal(original, layer))
                    self.assertTrue(torch.equal(kv.gather(layer, slots).cpu(), host[:, :11]))

    def test_cpu(self):
        self.parity("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU")
    def test_gpu(self):
        self.parity("cuda")

    def test_reject_before_writing(self):
        layer = torch.zeros(3, 1, 4, 6)
        a = torch.ones(2, 1, 3)
        first = (0, 1, a)
        for second in [(2, 3, a), (0, 1, a), (1, 3, a), (1, 2, a.half()),
                       (1, 2, a[..., :2]), (1, 1, a)]:
            with self.assertRaises(ValueError):
                kv.inject_chunks(layer, [first, second], torch.arange(2), 24)
        for slots in [[-1], [12], [0, 1]]:
            with self.assertRaises((ValueError, IndexError)):
                kv.inject_chunks(layer, [first], torch.tensor(slots), 24)
        with self.assertRaises(ValueError):
            kv.inject_chunks(layer, [first], torch.arange(1), 23)
        self.assertEqual(kv.inject_chunks(layer, [], torch.arange(0), 24), 0)
        self.assertEqual(torch.count_nonzero(layer).item(), 0)


if __name__ == "__main__":
    unittest.main()
