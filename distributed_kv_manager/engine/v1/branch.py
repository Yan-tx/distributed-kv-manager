"""Find reusable slices of a physical record in a bounded number of reads.

The page index orders a segment by its first chained 256-token ID followed
by one cumulative tag per 16-token page. Up to eight coarse ranges locate
the deepest matching group and detect ties. Only ties require a second
transaction, over the remaining candidate page depths. A final fresh
metadata lookup authorizes the exact record. The original chunk-only route
is still available when page indexing is disabled or older data is read.
"""
from dataclasses import dataclass
import os
import re
import hashlib

_ID = re.compile("[0-9a-f]{32}")
UNIT = 256
STRIDE = 8
PAGE = 16


def page_tags(packed, ids):
    """One 16-byte tag per page after the first indexed 256 tokens.

    Each group starts with its preceding *chained* ID, so tags are bound
    to the previous tokens and multimodal context. Inputs are u32 LE bytes.
    The first 256 tokens are already covered by the routing key.
    """
    n, rem = divmod(len(packed), 4)
    if rem or not n or n % PAGE or (n + UNIT - 1) // UNIT != len(ids):
        raise ValueError("inconsistent page tag coverage")
    return b"".join(_group_tags(packed, pos, min(n, pos + UNIT), ids[pos // UNIT - 1])
                    for pos in range(UNIT, n, UNIT))


def _group_tags(packed, start, stop, parent):
    hasher = hashlib.blake2b(bytes.fromhex(parent), digest_size=16, person=b"dkv-page-v1")
    tags = bytearray()
    for page in range(start, stop, PAGE):
        hasher.update(packed[page * 4:(page + PAGE) * 4])
        tags.extend(hasher.digest())
    return bytes(tags)



@dataclass(frozen=True)
class Path:
    start: int
    ids: tuple[str, ...]
    tags: bytes = b""

    def __post_init__(self):
        if (self.start < 0 or self.start % (UNIT * STRIDE)
                or not 1 <= len(self.ids) <= STRIDE
                or any(not _ID.fullmatch(h) for h in self.ids)):
            raise ValueError("invalid branch key")

    def prefix(self, root):
        # The chained first digest also distinguishes siblings with different
        # parents, including a different multimodal context.
        return f"__branches_v1__/{root.strip('/')}/{self.start:x}/{self.ids[0]}"

    def _page_prefix(self, root):
        return f"__pages_v1__/{root.strip('/')}/{self.start:x}/{self.ids[0]}/"

    def key(self, root):
        if self.tags:
            return self._page_prefix(root) + self.tags.hex() + "!" + self.ids[-1]
        return self.prefix(root) + "".join(self.ids[1:])

    def candidates(self, root, client):
        prefix = self.prefix(root)
        target = prefix + "".join(self.ids[1:])
        starts = [target[:len(prefix) + 32*i] for i in reversed(range(len(self.ids)))]
        for key, raw in client.get_branch_candidates(starts):
            if not key.startswith(prefix) or not raw or len(raw) != 4:
                continue
            tail = key[len(prefix):]
            if len(tail) % 32 or len(tail) > (STRIDE - 1) * 32:
                continue
            ids = (self.ids[0],) + tuple(tail[i:i+32] for i in range(0, len(tail), 32))
            if any(not _ID.fullmatch(h) for h in ids):
                continue
            end = int.from_bytes(raw[:4], "big")
            length = end - self.start
            if not (len(ids)-1)*UNIT < length <= len(ids)*UNIT or length % 16:
                continue
            n = 0
            for a, b in zip(ids, self.ids):
                if a != b:
                    break
                n += 1
            yield n, Path(self.start, ids), end

    def _page_match(self, root, client, ends, packed):
        prefix = self._page_prefix(root)
        query = page_tags(packed, self.ids).hex()
        pages = len(query) // 32
        width = UNIT // PAGE

        def probe(depths, limit):
            starts = [prefix + query[:32*n] for n in depths]
            for key, raw in client.get_branch_candidates(starts, limit):
                if not key.startswith(prefix) or not raw or len(raw) != 4:
                    continue
                tags, sep, name = key[len(prefix):].partition("!")
                end = int.from_bytes(raw, "big")
                tail = end - self.start - UNIT
                if (not sep or not _ID.fullmatch(name) or not 0 < tail <= (STRIDE-1)*UNIT
                        or tail % PAGE or len(tags) != 32*(tail//PAGE)
                        or not re.fullmatch("[0-9a-f]+", tags)):
                    continue
                depth = 0
                while depth < min(pages, tail//PAGE):
                    offset = depth * 32
                    if query[offset:offset+32] != tags[offset:offset+32]:
                        break
                    depth += 1
                yield key, (depth, name, end)

        # Limit two detects ambiguity even when two siblings share the
        # same entire 256-token route. The limit bounds returned records,
        # not the server's work counting keys within a large etcd range.
        boundaries = range(pages // width * width, -1, -width)
        found = dict(probe(boundaries, 2))
        if not found:
            return None
        best = max(row[0] for row in found.values())
        floor = best // width * width
        ceiling = min(pages, floor + width - 1)
        if best < ceiling and sum(row[0] >= floor for row in found.values()) > 1:
            # The next complete group was empty. One live key suffices at
            # each remaining page depth; no per-sibling scan is required.
            found.update(probe(range(ceiling, best, -1), 1))
        for key, (depth, name, physical_end) in sorted(
                found.items(), key=lambda item: -item[1][0]):
            end = self.start + UNIT + depth * PAGE
            if end <= min(physical_end, ends[-1]) and client.validate_branch(
                    os.path.join(root, name), key, physical_end):
                return Slice(self.start, end, name, physical_end)
        return None

    def resolve(self, root, client, ends, packed=None):
        if packed:
            match = self._page_match(root, client, ends, packed)
            if match is not None:
                return match
        # Earlier chunk-only records, including short physical tails.
        best = None
        for count, donor, physical_end in self.candidates(root, client):
            if not count:
                continue
            end = ends[count - 1]
            if not self.start < end <= physical_end or (best and end <= best.end):
                continue
            name = donor.ids[-1]
            folder = os.path.join(root, name)
            if client.validate_branch(folder, donor.key(root), physical_end):
                best = Slice(self.start, end, name, physical_end)
        return best


@dataclass(frozen=True)
class Slice:
    start: int
    end: int
    name: str
    physical_end: int

    @property
    def record_tokens(self):
        return self.physical_end - self.start
