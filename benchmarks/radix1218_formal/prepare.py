"""Generate controlled, disjoint requests with fixed SCBench text and Qwen tokenization."""

import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

ds = Path(
    "/mnt/data/tiexin/datasets/scbench/scbench_qa_eng/test-00000-of-00001.parquet"
)
tok = Path("/mnt/data/tiexin/models/Qwen2.5-7B-Instruct/tokenizer.json")
t = Tokenizer.from_file(str(tok))
table = pq.read_table(ds)
encode = lambda s: t.encode(s, add_special_tokens=False).ids
work = []
for i, (label, n, c, repeat) in enumerate(
    [
        ("warmup", 8192, 1, 1),
        ("short", 8192, 1, 5),
        ("long", 32768, 1, 3),
        ("c4", 8192, 4, 3),
        ("c8", 8192, 8, 3),
        ("c16", 8192, 16, 3),
    ]
):
    for r in range(repeat):
        for j in range(c):
            ix = len(work)
            row = ix % table.num_rows
            context = table["context"][row].as_py()
            turns = table["multi_turns"][row].as_py()
            pre = encode(
                f"<|im_start|>user\nReading task {ix:04d}. Use the following passage.\n"
            )
            post = encode(
                "\nQuestion: "
                + turns[0]["input"]
                + "\nAnswer briefly.<|im_end|>\n<|im_start|>assistant\n"
            )
            cut = n + 1 - len(post)
            ids = (pre + encode(context[: n * 6]))[:cut] + post
            suffix = encode("\nAlternate passage:\n" + context[-n * 6 :])
            if ids[4608] == suffix[0]:
                suffix[0] = encode(" Alternate")[0]
            branch = ids[:4608] + suffix[: cut - 4608] + post
            assert len(ids) == len(branch) == n + 1 and ids[4608] != branch[4608], (
                ix,
                len(ids),
                len(branch),
            )
            work.append(
                {
                    "label": label,
                    "c": c,
                    "r": r,
                    "j": j,
                    "idx": ix,
                    "row": row,
                    "n": n,
                    "source": ids,
                    "fork": branch,
                }
            )
assert len({tuple(x["source"][:256]) for x in work}) == len(work)
output = Path(sys.argv[1])
output.write_text(json.dumps(work, separators=(",", ":")))
for f in (ds, tok, output):
    print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())
