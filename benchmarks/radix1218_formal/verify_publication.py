"""Verify persisted etcd manifests and READY flags after shutting down the worker."""

import json
import sys
from pathlib import Path

import etcd3
from strict_log import Log

from distributed_kv_manager.metadata.etcd import KVMetadata
from distributed_kv_manager.metadata.v1.metadata import V1MetadataClient


def verify(root, peer=False):
    cfg = json.loads((root / ("peer.json" if peer else "config.json")).read_text())[
        "kv_transfer_config"
    ]
    expected = {}
    for i in range(28):
        log = Log(Path(cfg["remote_dir"]) / f"layer.{i}.kvlog")
        name = f"model.layers.{i}.self_attn.attn"
        sizes = {
            f"{h}/{name}.kvbin": 19 + (end - start) * 2048
            for line in (root / "events.jsonl").read_text().splitlines()
            if (e := json.loads(line))["event"] == "meta"
            for _, store, _, _, _, ranges in e["items"]
            if store
            for start, end, h in ranges
        }
        log.scan(set(sizes), sizes=sizes)
        for key, (off, size, _) in log.entries.items():
            h = key.split("/")[0]
            expected.setdefault(h, {})[name] = {
                "p": key,
                "o": off,
                "s": size,
                "f": "raw",
            }
    assert expected
    client = etcd3.client()
    prefix = cfg["radix_meta_prefix"] + "/"
    records = {
        meta.key.decode()[len(prefix) :]: (value, meta.mod_revision)
        for value, meta in client.get_prefix(prefix)
    }
    txns = set()
    for h, layers in expected.items():
        assert len(layers) == 28
        size = sum(v["s"] for v in layers.values())
        folder = cfg["dkv_storage_path"] + "/" + h
        manifest, mr = records["__manifest__/" + h]
        meta, kr = records[folder.lstrip("/")]
        state, sr = records[
            "research/frontier_state/" + V1MetadataClient._escape_key(folder)
        ]
        assert json.loads(manifest) == {"v": 1, "layers": layers}
        meta = KVMetadata.unpack(meta)
        state = json.loads(state)
        assert meta.file_path == folder and meta.status == 1
        assert meta.file_size == size == state["file_size"]
        assert int(meta.token_idx) == state["num_tokens"]
        assert state["readiness"] == "FULL_READY"
        if cfg.get("v1_batch_publish"):
            assert mr == sr == kr
            txns.add(mr)
    print("verified publication", root.name, len(expected), len(txns), flush=True)
    (root / "publication.json").write_text(
        json.dumps(
            {
                "prefixes": len(expected),
                "layers": len(expected) * 28,
                "transactions": len(txns),
            }
        )
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]), "--peer" in sys.argv)
