"""Build a standalone packet from pinned Git trees and the local ms_lab4 export."""

import hashlib, io, json, shutil, subprocess, tarfile
from pathlib import Path

here = Path(__file__).resolve().parent
repo = here.parents[1]
src = here.parent / "radix1218_formal"
kit = Path("kit")
kit.mkdir(exist_ok=True)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def script(name, path, edits=()):
    s = path.read_text(encoding="utf8")
    for old, new in edits:
        assert old in s, old
        s = s.replace(old, new)
    (kit / name).write_bytes(s.encode())


def git(*args):
    return subprocess.check_output(["git", "-c", "core.autocrlf=false", "-C", str(repo), *args])


revs = {}
for tag, ref in [("base", "9df5c94"), ("opt", "5246d00")]:
    revs[tag] = git("rev-parse", ref).decode().strip()
    dest = kit / tag
    tree = git(
        "archive", ref, "distributed_kv_manager", "configs", "sitecustomize.py", "config.json"
    )
    with tarfile.open(fileobj=io.BytesIO(tree)) as t:
        t.extractall(dest, filter="data")
    tracked = (
        git(
            "ls-tree",
            "-r",
            ref,
            "distributed_kv_manager",
            "configs",
            "sitecustomize.py",
            "config.json",
        )
        .decode()
        .splitlines()
    )
    for row in tracked:
        meta, key = row.split("\t")
        data = (dest / key).read_bytes()
        assert (
            hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            == meta.split()[-1]
        ), key
    assert {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()} == {
        r.split("\t")[1] for r in tracked
    }
(kit / "revisions.json").write_bytes(json.dumps(revs, indent=2).encode())
for folder in ["deps", "archive", "bin"]:
    shutil.copytree(
        folder, kit / folder, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
    )
for name in ["runtime.lock", "build.lock", "base-model-fingerprints.txt"]:
    shutil.copy2(Path("../radix026-f05/kit") / name, kit / name)
for path in here.iterdir():
    if path.suffix in (".py", ".sh", ".md") and path.name != "pack.py":
        script(path.name, path)
for name in ["analyze.py", "strict_log.py", "verify_publication.py", "version_report.py"]:
    script(name, src / name)
script("dkv_refine_replay.py", src.parent / "dkv_refine_replay.py")
script("digest.py", src / "digest.py", [('Path("/fast") / args.run.name', "args.run")])
script(
    "dkv_measure_connector.py",
    src / "dkv_measure_connector.py",
    [('"radix021"', '"base"'), ('"radix261218"', '"opt"')],
)
script(
    "scbench_report.py",
    src / "scbench_report.py",
    [
        (
            "from version_report import TAGS, busy_intervals, overlaps",
            'from version_report import busy_intervals, overlaps\nTAGS = ("base", "opt")',
        ),
        ('"radix021"', '"base"'),
        ('"radix261218"', '"opt"'),
        ('    assert f"removed /fast/{tag}," in (root / "versions.log").read_text()\n', ""),
        ('rid = row["id"] + "-"', 'rid = row["id"]'),
        ('e["req"].startswith(rid)', '(e["req"] == rid or e["req"].startswith(rid + "-"))'),
        ("if not req.startswith(rid):", 'if req != rid and not req.startswith(rid + "-"):'),
    ],
)
script(
    "scbench_client.py",
    kit / "archive/scbench_client.py",
    [
        ("127.0.0.1:8121", "127.0.0.1:18540"),
        (
            'root = Path("/exp")',
            'import os\nroot = Path(os.environ.get("SC_OUT", "."))\narchive = Path(__file__).resolve().parent / "archive"',
        ),
        (
            "tag, mode = sys.argv[1:]",
            'tag, mode = sys.argv[1:] if __name__=="__main__" else ("offline","initial")',
        ),
        ('(root / "inputs.json")', '(archive / "inputs.json")'),
        ('(root / "reference.json")', '(archive / "reference.json")'),
        ('shutil.disk_usage("/fast")', "shutil.disk_usage(out)"),
        ("nv.nvmlInit()\ndevice = nv.nvmlDeviceGetHandleByIndex(0)", "device = None"),
        (
            "    asyncio.run(main())",
            "    nv.nvmlInit()\n    device = nv.nvmlDeviceGetHandleByIndex(0)\n    asyncio.run(main())",
        ),
    ],
)
files = sorted(
    p
    for p in kit.rglob("*")
    if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS"
)
manifest = kit / "SHA256SUMS"
manifest.write_bytes(
    "".join(f"{sha(p)}  {p.relative_to(kit).as_posix()}\n" for p in files).encode()
)
bundle = Path("radix026-scbench.tar.gz")
with tarfile.open(bundle, "w:gz", compresslevel=2) as t:
    for p in files + [manifest]:
        info = t.gettarinfo(str(p), arcname=p.as_posix())
        info.mode = 0o755 if p.name in ("etcd", "launch.sh") else 0o644
        with p.open("rb") as fp:
            t.addfile(info, fp)
Path(str(bundle) + ".sha256").write_bytes(f"{sha(bundle)}  {bundle.name}\n".encode())
print(len(files), sha(bundle), bundle.stat().st_size)
