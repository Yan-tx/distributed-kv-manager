#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def du(path: Path) -> str:
    try:
        return subprocess.check_output(["du", "-sh", str(path)], text=True).split()[0]
    except Exception as exc:  # noqa: BLE001
        return str(exc)


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--as13000-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    summary: dict = {
        "run_root": str(args.run_root),
        "as13000_dir": str(args.as13000_dir),
        "as13000_storage": du(args.as13000_dir),
        "cases": {},
    }

    for case_name, label in [
        ("native", "native vLLM"),
        ("lmcache_cpu", "LMCache CPU no-backend"),
        ("dkv_as13000", "DKV AS13000"),
    ]:
        data = read_json(args.run_root / "results" / f"{case_name}_sample8.json")
        if data is None:
            status_path = args.run_root / "results" / f"{case_name}.status"
            summary["cases"][case_name] = {
                "status": status_path.read_text(errors="ignore") if status_path.exists() else "not run"
            }
            continue
        summary["cases"][case_name] = data.get("phases", {})
        for phase in ["materialize", "same-instance", "restart-warm"]:
            phase_data = data.get("phases", {}).get(phase, {})
            rows.append(
                [
                    label,
                    phase,
                    phase_data.get("ok", 0),
                    phase_data.get("mean_ttft_s"),
                    phase_data.get("mean_tpot_s"),
                    phase_data.get("mean_total_s"),
                    phase_data.get("accuracy"),
                    phase_data.get("parse_rate"),
                ]
            )

    evidence = {}
    for case_name in ["native", "lmcache_cpu", "dkv_as13000"]:
        log_path = args.run_root / "logs" / f"{case_name}_service.log"
        if not log_path.exists():
            continue
        lines = log_path.read_text(errors="ignore").splitlines()
        evidence[case_name] = [
            line.strip()
            for line in lines
            if "Prefix cache hit rate" in line
            or "External prefix cache hit rate" in line
            or "LMCache" in line and ("hit" in line.lower() or "lookup" in line.lower())
        ][-20:]
    summary["log_evidence"] = evidence

    out_json = args.run_root / "results" / "as13000_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = []
    md.append("# AS13000 DKV 长上下文压力测试摘要\n\n")
    md.append(f"Run root: `{args.run_root}`\n\n")
    md.append(f"AS13000 KV dir: `{args.as13000_dir}`\n\n")
    md.append(f"AS13000 storage used: `{summary['as13000_storage']}`\n\n")
    md.append("| path | phase | ok | mean TTFT(s) | mean TPOT(s) | mean total(s) | accuracy | parse_rate |\n")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for row in rows:
        values = [f"{value:.4f}" if isinstance(value, float) else str(value) for value in row]
        md.append("| " + " | ".join(values) + " |\n")
    md.append("\n## Interpretation Notes\n\n")
    md.append("- `materialize` 是首次写入/预填充；DKV 这里通常更慢，因为会把 KV 写入 AS13000。\n")
    md.append("- `same-instance` 主要体现进程内 cache 和调度热态，不是 DKV 的核心优势场景。\n")
    md.append("- `restart-warm` 是关键场景：native 重启后需要重新 prefill，DKV 应从 AS13000 恢复 KV。\n")
    md.append("- 如果日志中 DKV 出现 `External prefix cache hit rate: 100.0%`，说明跨重启外部 KV 命中生效。\n")
    out_md = args.run_root / "results" / "as13000_summary.md"
    out_md.write_text("".join(md), encoding="utf-8")

    print(out_md)
    print(out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
