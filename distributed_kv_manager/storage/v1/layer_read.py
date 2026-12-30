"""A borrowed slice of a single host staging slot. Never cache this memory."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LayerRead:
    path: str
    header: bytes
    key: memoryview
    value: memoryview
    # Set only for exclusive slices of a validated, non-overlapping window.
    disjoint: bool = False

    @property
    def size(self) -> int:
        return len(self.header) + self.key.nbytes + self.value.nbytes

    def copy_from(self, data: bytes | memoryview) -> bool:
        if len(data) != self.size or data[:len(self.header)] != self.header:
            return False
        import numpy as np

        # Release the GIL during large copies, as in the ordinary packed path.
        offset = len(self.header)
        for dst in (self.key, self.value):
            target = np.frombuffer(dst, dtype=np.uint8)
            target[:] = np.frombuffer(
                data, dtype=np.uint8, count=dst.nbytes, offset=offset
            )
            offset += dst.nbytes
        return True
