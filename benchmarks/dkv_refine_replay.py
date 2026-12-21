"""Chronological, offline radix replay. See docs/radix1218-results.md for the event format."""

import argparse
import hashlib
import json
import math
import random
import struct
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

FINE = 256
GROUP = 2048
LAYOUTS = {"2048x1": (GROUP, 1), "256x8": (FINE, 8), "256x1": (FINE, 1)}
SPARSE = "256x8"
BYTES_PER_TOKEN = 32 * 2 * 8 * 128 * 2
BASE_ENTRY_BYTES = 48  # namespace ID, start, end, generation (4 x u64), digest (16)


def chain(tokens, chunk, mm_hashes=()):
    """Reproduce the fixed V1 cumulative digest for already aligned tokens."""
    previous = "|".join(mm_hashes).encode()
    result = {}
    for start in range(0, len(tokens), chunk):
        part = tokens[start:start + chunk]
        data = struct.pack(f"<{len(part)}I", *(int(token) & 0xFFFFFFFF for token in part))
        previous = hashlib.md5((previous + b"\0" if previous else b"") + data).digest()
        result[start + len(part)] = previous.hex()
    return result


def parse_query(event):
    if "tokens" in event:
        tokens = event["tokens"]
        size = len(tokens)
        hashes = {n: chain(tokens, n, event.get("mm_hashes", [])) for n in (FINE, GROUP)}
    else:
        size = event["length"]
        hashes = {}
        for n in (FINE, GROUP):
            values = event["hashes"][str(n)]
            ends = [min(pos + n, size) for pos in range(0, size, n)]
            if len(values) != len(ends) or any(
                len(value) != 32 or len(bytes.fromhex(value)) != 16 for value in values
            ):
                raise ValueError("missing or malformed cumulative digests")
            hashes[n] = dict(zip(ends, (value.lower() for value in values)))
    local = event["local"]
    if (size != event.get("length", size) or size < 0 or size % 16
            or not isinstance(local, int) or not 0 <= local <= size):
        raise ValueError("use effective tokens after removing the last token and aligning to 16")
    return size, hashes


@dataclass(frozen=True)
class Segment:
    namespace: str
    start: int
    end: int
    digest: str
    generation: int
    fine: tuple
    expires: float = math.inf

    @property
    def key(self):
        return self.namespace, self.start, self.end, self.digest

    @property
    def candidate_key(self):
        return self.namespace, self.start, self.fine[0]

    @property
    def length(self):
        return self.end - self.start


class Layout:
    def __init__(self, name, capacity):
        self.name = name
        self.chunk, self.stride = LAYOUTS[name]
        self.capacity = capacity
        self.live = OrderedDict()
        self.latest = {}
        self.candidates = {}
        self.occupied = self.evictions = self.peak = self.probes = 0
        self.extra_bytes = self.peak_extra = self.peak_index = 0

    def segments(self, namespace, hashes, generation=0, expires=math.inf):
        start = 0
        values = list(hashes[self.chunk].items())
        for i, (end, digest) in enumerate(values, 1):
            if i % self.stride and i < len(values):
                continue
            fine = ()
            if self.name == SPARSE:
                fine = tuple(hashes[FINE][min(pos + FINE, end)] for pos in range(start, end, FINE))
            yield Segment(namespace, start, end, digest, generation, fine, expires)
            start = end

    def remove(self, key):
        old = self.live.pop(key, None)
        if old is None:
            return
        self.occupied -= old.length
        self.evictions += 1
        if old.fine and self.candidates.get(old.candidate_key) is old:
            self.candidates.pop(old.candidate_key)
            self.extra_bytes -= BASE_ENTRY_BYTES + 16 * len(old.fine)

    def change(self, segment, available):
        key = segment.key
        last = self.latest.get(key, -1)
        if segment.generation < last:
            return
        if segment.generation == last and available:
            return  # No resurrection of a retired generation.
        self.latest[key] = segment.generation
        self.remove(key)
        if not available or segment.length > self.capacity:
            return
        while self.occupied + segment.length > self.capacity:
            self.remove(next(iter(self.live)))
        self.live[key] = segment
        self.occupied += segment.length
        if segment.fine and segment.length > FINE:
            old = self.candidates.get(segment.candidate_key)
            if old:
                self.extra_bytes -= BASE_ENTRY_BYTES + 16 * len(old.fine)
            self.candidates[segment.candidate_key] = segment
            self.extra_bytes += BASE_ENTRY_BYTES + 16 * len(segment.fine)
        self.peak = max(self.peak, self.occupied)
        self.peak_extra = max(self.peak_extra, self.extra_bytes)
        self.peak_index = max(self.peak_index, len(self.live) * BASE_ENTRY_BYTES)

    def match(self, ns, hashes):
        segments = list(self.segments(ns, hashes))
        self.probes += len(segments)  # v1 batched matcher probes all checkpoints
        end = 0
        for s in segments:
            if s.key not in self.live:
                break
            end = s.end
        return end


def refine(source, hashes, p, length):
    end = p
    comparisons = 0
    for pos, digest in enumerate(source.fine, 1):
        boundary = p + pos * FINE
        if boundary >= source.end or boundary > length:
            break
        comparisons += 1
        if hashes[FINE][boundary] != digest:
            break
        end = boundary
    return end, comparisons


class Replay:
    def __init__(self, capacity=131072, bytes_per_token=BYTES_PER_TOKEN):
        if capacity <= 0 or bytes_per_token <= 0:
            raise ValueError("capacity and bytes per token must be positive")
        self.layouts = {name: Layout(name, capacity) for name in LAYOUTS}
        self.requests = {}
        self.rows = []
        self.time = -math.inf
        self.published = 0
        self.bytes_per_token = bytes_per_token

    def process(self, event):
        now = event["time"]
        if not math.isfinite(now) or now < self.time:
            raise ValueError("events must be supplied in chronological order")
        self.time = now
        for layout in self.layouts.values():
            for key, segment in list(layout.live.items()):
                if segment.expires <= now:
                    layout.remove(key)
        ns, req = event["namespace"], event["id"]
        if not isinstance(ns, str) or not ns or not req:
            raise ValueError("namespace and anonymous id are required")
        identity = ns, req
        kind = event["event"]
        if kind == "query":
            if identity in self.requests:
                raise ValueError("query IDs must be unique within each namespace")
            size, hashes = parse_query(event)
            self.requests[identity] = size, hashes
            row = self.query(ns, req, size, hashes, event["local"])
            self.rows.append(row)
            return row
        if kind not in ("publish", "evict") or identity not in self.requests:
            raise ValueError("publish/evict must refer to an earlier query")
        size, hashes = self.requests[identity]
        generation = event["generation"]
        if not isinstance(generation, int) or generation < 0:
            raise ValueError("invalid generation")
        lo, hi = event.get("start", 0), event.get("end", size)
        if not 0 <= lo <= hi <= size:
            raise ValueError("invalid source range")
        expires = event.get("expires", math.inf)
        ready = (kind == "publish" and expires > now
                 and event.get("state", "FULL_READY") == "FULL_READY"
                 and all(event.get(key, True) is True for key in
                         ("readable", "complete", "valid", "all_layers")))
        if kind == "publish":
            self.published += 1
        for layout in self.layouts.values():
            # Only whole checkpoints contained in this publication interval.
            for seg in layout.segments(ns, hashes, generation, expires):
                if lo <= seg.start and seg.end <= hi:
                    layout.change(seg, ready)

    def query(self, ns, req, length, hashes, local):
        ends = {name: layout.match(ns, hashes) for name, layout in self.layouts.items()}
        p = ends[SPARSE]
        layout = self.layouts[SPARSE]
        q = oracle = p
        lookups = comparisons = source_length = 0
        if p + FINE <= length:
            lookups = 1
            source = layout.candidates.get((ns, p, hashes[FINE][p + FINE]))
            if source is not None and layout.live.get(source.key) is source:
                q, comparisons = refine(source, hashes, p, length)
                source_length = source.length
            # Same capacity, visibility and ordinary prefix as the one-candidate run.
            # The cumulative digest also checks the prefix preceding the source.
            for segment in layout.live.values():
                if segment.namespace == ns and segment.start == p:
                    end, _ = refine(segment, hashes, p, length)
                    oracle = max(oracle, end)
        assert p <= q <= oracle <= length and comparisons <= 8
        ends.update(candidate=q, oracle=oracle)
        useful = {name: max(0, end - local) for name, end in ends.items()}
        gain = useful["candidate"] - useful[SPARSE]
        return dict(id=req, length=length, local=local, ends=ends, useful=useful,
                    gain=gain, ideal_gain=useful["oracle"] - useful[SPARSE],
                    lookups=lookups, comparisons=comparisons,
                    full_read_tokens=source_length if gain else 0)

    def report(self):
        n = len(self.rows)
        gain = sum(r["gain"] for r in self.rows)
        ideal = sum(r["ideal_gain"] for r in self.rows)
        sparse = self.layouts[SPARSE]
        summary = {}
        for name in (*LAYOUTS, "candidate", "oracle"):
            useful = [r["useful"][name] for r in self.rows]
            summary[name] = dict(effective_tokens=sum(useful),
                                 hit_fraction=sum(t > 0 for t in useful) / n if n else None)
            if name in self.layouts:
                layout = self.layouts[name]
                summary[name].update(peak_payload_tokens=layout.peak, evictions=layout.evictions,
                                     checkpoint_probes=layout.probes,
                                     peak_base_index_bytes=layout.peak_index)
        return dict(queries=n, publications=self.published, capacity_tokens=sparse.capacity,
                    bytes_per_token=self.bytes_per_token, policies=summary,
                    extra_tokens=gain, ideal_extra_tokens=ideal,
                    requests_with_gain=sum(r["gain"] > 0 for r in self.rows) / n if n else None,
                    fraction_of_ideal=gain / ideal if ideal else None,
                    candidate_probes=sum(r["lookups"] for r in self.rows),
                    comparisons=sum(r["comparisons"] for r in self.rows),
                    peak_extra_index_bytes=sparse.peak_extra,
                    extra_read_bytes_prefix=gain * self.bytes_per_token,
                    extra_read_bytes_full=sum(r["full_read_tokens"] for r in self.rows)
                    * self.bytes_per_token, time_benefit=None)


def synthetic(seed):
    rng = random.Random(seed)
    source = [rng.randrange(32000) for _ in range(8192)]
    yield dict(event="query", namespace="synthetic", time=0, id="A", tokens=source, local=0)
    yield dict(event="publish", namespace="synthetic", time=1, id="A", generation=1)
    for i, shared in enumerate((0, 4096, 4352, 4608, 6143, 6144, 8192, 4608, 4608)):
        length = 4608 if i == 7 else 8192
        yield dict(event="query", namespace="synthetic", time=i + 2, id=f"B{i}",
                   tokens=source[:shared] + [32000 + i] * (length - shared),
                   local=4352 if i == 8 else 0)


def read_events(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", action="store_true")
    group.add_argument("--input", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--capacity-tokens", type=int, default=131072)
    parser.add_argument("--bytes-per-token", type=int, default=BYTES_PER_TOKEN)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    sim = Replay(args.capacity_tokens, args.bytes_per_token)
    events = synthetic(args.seed) if args.synthetic else read_events(args.input)
    for i, event in enumerate(events, 1):
        try:
            sim.process(event)
        except (KeyError, ValueError, TypeError) as exc:
            parser.error(f"event {i}: {exc}")
    report = sim.report()
    report["input"] = "synthetic" if args.synthetic else "trace"
    if not sim.published:
        report["input"] = "no publications; cold queries only"
    if args.details:
        report["rows"] = sim.rows
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
