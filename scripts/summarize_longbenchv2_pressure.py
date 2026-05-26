#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
from pathlib import Path


def du(path: Path) -> str:
    try:
        return subprocess.check_output(["du", "-sh", str(path)], text=True).split()[0]
    except Exception as exc:  # noqa: BLE001
        return str(exc)


def main() -> None:
    root = Path("/mnt/data/tiexin/longctx_runs/longbenchv2_official_20260525_191746")
    summary = {
        "run_root": str(root),
        "valid_results": {},
        "invalid_or_blocked": {},
        "storage": {"kv": du(root / "kv"), "lmcache": du(root / "lmcache")},
    }
    rows = []
    for name, label in [("native", "native vLLM"), ("dkv_radix", "DKV radix/append")]:
        data = json.loads((root / "results" / f"{name}_sample8.json").read_text(encoding="utf-8"))
        summary["valid_results"][name] = data["phases"]
        for phase in ["materialize", "same-instance", "restart-warm"]:
            phase_summary = data["phases"][phase]
            rows.append(
                [
                    label,
                    phase,
                    phase_summary.get("ok", 0),
                    phase_summary.get("mean_ttft_s"),
                    phase_summary.get("mean_tpot_s"),
                    phase_summary.get("mean_total_s"),
                    phase_summary.get("accuracy"),
                    phase_summary.get("parse_rate"),
                ]
            )

    summary["invalid_or_blocked"]["lmcache_limited"] = {
        "config": "LMCacheConnectorV1, local_cpu=true, max_local_cpu_size=20GB, local_disk=null, remote_url=null",
        "status": "no uncontaminated complete run",
        "details": [
            "Initial attempts with TMPDIR under /mnt/data/tiexin/tmp failed because LMCache lookup IPC path exceeded 107 bytes and caused EngineCore AssertionError/HTTP 500.",
            "After moving TMPDIR to /tmp/lm, LMCache initialized and progressed, but external ft2-official GPU jobs started during the run; those attempts were aborted and excluded.",
        ],
    }

    logs = {}
    for name, filename, pattern in [
        ("native_prefix", "native_service.log", "Prefix cache hit rate"),
        ("dkv_external", "dkv_radix_service.log", "External prefix cache hit rate"),
    ]:
        file = root / "logs" / filename
        values = []
        if file.exists():
            values = [line.strip() for line in file.read_text(errors="ignore").splitlines() if pattern in line]
        logs[name] = values[-8:]
    summary["log_evidence"] = logs

    (root / "results" / "longbenchv2_pressure_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md = []
    md.append("# LongBench v2 工作集压力测试摘要\n\n")
    md.append(f"Run root: `{root}`\n\n")
    md.append("## 配置\n\n")
    md.append("- 数据：LongBench v2 official sample8，8 个不同长请求，重复执行 materialize / same-instance / restart-warm。\n")
    md.append("- 模型：Qwen2.5-7B-Instruct-1M，max_model_len=131072，max_prompt_tokens=120000，max_output_tokens=128。\n")
    md.append("- GPU 限制：gpu_memory_utilization=0.50，max_num_batched_tokens=16384，max_num_seqs=1。\n")
    md.append("- DKV：radix + append，KV 持久化到本 run 的 `/kv`。\n")
    md.append("- LMCache limited：local CPU 20GB，无 disk/remote backend；未得到无干扰完整结果。\n\n")
    md.append("## 有效结果\n\n")
    md.append("| path | phase | ok | mean TTFT(s) | mean TPOT(s) | mean total(s) | accuracy | parse_rate |\n")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for row in rows:
        formatted = [f"{value:.4f}" if isinstance(value, float) else str(value) for value in row]
        md.append("| " + " | ".join(formatted) + " |\n")
    md.append("\n## 存储\n\n")
    md.append(f"- DKV KV 目录：`{root / 'kv'}`，当前占用 {summary['storage']['kv']}。\n")
    md.append(f"- LMCache 目录：`{root / 'lmcache'}`，当前占用 {summary['storage']['lmcache']}。\n\n")
    md.append("## LMCache 状态\n\n")
    for detail in summary["invalid_or_blocked"]["lmcache_limited"]["details"]:
        md.append(f"- {detail}\n")
    md.append("\n## 注意\n\n")
    md.append("- 模型输出在该配置下仍是重复数字/token，LongBench v2 accuracy/parse_rate 均为 0，不能作为精度结论；延迟和缓存行为可参考。\n")
    md.append("- DKV restart-warm 日志出现 External prefix cache hit rate 100.0%，native restart 后 prefix cache hit 回到 0%。\n")
    (root / "results" / "longbenchv2_pressure_summary.md").write_text("".join(md), encoding="utf-8")

    print(root / "results" / "longbenchv2_pressure_summary.md")
    print(root / "results" / "longbenchv2_pressure_summary.json")


if __name__ == "__main__":
    main()
