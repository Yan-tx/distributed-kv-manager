#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^ \t]+)")
NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
BENCH_HEADER_RE = re.compile(
    r"benchmark\s+(?P<phase>\S+)\s+dataset=(?P<dataset>\S+)\s+"
    r"np=(?P<num_prompts>\S+)\s+rr=(?P<request_rate>\S+)\s+mc=(?P<max_concurrency>\S+)"
)
BENCH_VALUE_RE = re.compile(r"^\s*(?P<label>[^:]+):\s*(?P<value>[-+]?\d+(?:\.\d+)?)\s*$")
BENCH_LABEL_MAP = {
    "Successful requests": "successful_requests",
    "Maximum request concurrency": "max_request_concurrency",
    "Request rate configured (RPS)": "request_rate_configured_rps",
    "Benchmark duration (s)": "benchmark_duration_s",
    "Total input tokens": "total_input_tokens",
    "Total generated tokens": "total_generated_tokens",
    "Request throughput (req/s)": "request_throughput_req_s",
    "Output token throughput (tok/s)": "output_token_throughput_tok_s",
    "Peak output token throughput (tok/s)": "peak_output_token_throughput_tok_s",
    "Peak concurrent requests": "peak_concurrent_requests",
    "Total Token throughput (tok/s)": "total_token_throughput_tok_s",
    "Mean TTFT (ms)": "ttft_mean_ms",
    "Median TTFT (ms)": "ttft_median_ms",
    "P99 TTFT (ms)": "ttft_p99_ms",
    "Mean TPOT (ms)": "tpot_mean_ms",
    "Median TPOT (ms)": "tpot_median_ms",
    "P99 TPOT (ms)": "tpot_p99_ms",
    "Mean ITL (ms)": "itl_mean_ms",
    "Median ITL (ms)": "itl_median_ms",
    "P99 ITL (ms)": "itl_p99_ms",
    "Mean E2EL (ms)": "e2el_mean_ms",
    "Median E2EL (ms)": "e2el_median_ms",
    "P99 E2EL (ms)": "e2el_p99_ms",
}


def coerce_value(value: str) -> Any:
    if value in ("True", "False"):
        return value == "True"
    if value in ("true", "false"):
        return value == "true"
    if value.endswith("ms") and NUMBER_RE.fullmatch(value[:-2]):
        try:
            return float(value[:-2])
        except Exception:
            pass
    try:
        if re.fullmatch(r"[-+]?\d+", value):
            return int(value)
        if NUMBER_RE.fullmatch(value):
            return float(value)
    except Exception:
        pass
    return value


def parse_kv_payload(line: str) -> dict[str, Any]:
    return {key: coerce_value(value) for key, value in KV_RE.findall(line)}


def parse_dkv_metrics_line(line: str) -> dict[str, Any] | None:
    if "[dkv_metrics]" not in line:
        return None
    parsed = parse_kv_payload(line)
    return parsed if parsed.get("event") else None


def parse_metadata_backend_line(line: str) -> dict[str, Any] | None:
    if "[dkv_metadata_backend]" not in line:
        return None
    parsed = parse_kv_payload(line)
    return parsed if parsed.get("backend") else None


def parse_block_pool_line(line: str) -> dict[str, Any] | None:
    if "[dkv_block_pool]" not in line:
        return None
    parsed = parse_kv_payload(line)
    return parsed if parsed.get("event") else None


def parse_cache_line(line: str) -> dict[str, Any] | None:
    if "[dkv_cache]" not in line:
        return None
    parsed = parse_kv_payload(line)
    return parsed if parsed.get("event") and parsed.get("layer") else None


PHASE1_MARKERS = {
    "[ttft_trace]": "ttft_trace",
    "[radix_profile]": "radix_profile",
    "[v1.remote_write]": "remote_write",
    "[pipeline]": "pipeline",
    "[wait_trace]": "wait_trace",
}


def _first_token_after_marker(line: str, marker: str) -> str:
    try:
        payload = line.split(marker, 1)[1].strip()
    except Exception:
        return ""
    if not payload:
        return ""
    return payload.split(None, 1)[0]


def parse_phase1_trace_line(line: str) -> dict[str, Any] | None:
    marker_token = ""
    marker = ""
    for token, name in PHASE1_MARKERS.items():
        if token in line:
            marker_token = token
            marker = name
            break
    if not marker:
        return None

    parsed = parse_kv_payload(line)
    event = parsed.get("event")
    first = _first_token_after_marker(line, marker_token)
    if not event:
        if marker == "remote_write":
            event = "remote_write"
        elif first and "=" not in first:
            event = first
        else:
            event = marker
        parsed["event"] = event
    parsed["marker"] = marker
    parsed["fields_json"] = json.dumps(parsed, ensure_ascii=False, sort_keys=True)
    return parsed


def iter_logs(root: Path):
    names = {"service.log", "driver.log"}
    for path in root.rglob("*.log"):
        if path.name in names or path.name.endswith(("_cold.log", "_hot.log")):
            yield path


def collect_log_metrics(
    root: Path,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    metrics: list[dict[str, Any]] = []
    backends: list[dict[str, Any]] = []
    block_pool: list[dict[str, Any]] = []
    cache_metrics: list[dict[str, Any]] = []
    phase1_traces: list[dict[str, Any]] = []
    for path in iter_logs(root):
        rel = str(path.relative_to(root))
        try:
            lines = path.read_text(errors="ignore").splitlines()
        except Exception:
            continue
        for lineno, line in enumerate(lines, 1):
            metric = parse_dkv_metrics_line(line)
            if metric is not None:
                metric["source"] = rel
                metric["line"] = lineno
                metrics.append(metric)
                continue
            block_pool_metric = parse_block_pool_line(line)
            if block_pool_metric is not None:
                block_pool_metric["source"] = rel
                block_pool_metric["line"] = lineno
                block_pool.append(block_pool_metric)
                continue
            cache_metric = parse_cache_line(line)
            if cache_metric is not None:
                cache_metric["source"] = rel
                cache_metric["line"] = lineno
                cache_metrics.append(cache_metric)
                continue
            backend = parse_metadata_backend_line(line)
            if backend is not None:
                backend["source"] = rel
                backend["line"] = lineno
                backends.append(backend)
                continue
            phase1_trace = parse_phase1_trace_line(line)
            if phase1_trace is not None:
                phase1_trace["source"] = rel
                phase1_trace["line"] = lineno
                phase1_traces.append(phase1_trace)
    return metrics, backends, block_pool, cache_metrics, phase1_traces


def _bench_phase_from_path(path: Path) -> str:
    stem = path.stem
    if stem.startswith("bench_"):
        return stem[len("bench_") :]
    return stem


def parse_benchmark_logs(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("bench_*.log")):
        row: dict[str, Any] = {
            "phase": _bench_phase_from_path(path),
            "source": str(path.relative_to(root)),
        }
        try:
            lines = path.read_text(errors="ignore").splitlines()
        except Exception:
            continue
        for line in lines:
            header = BENCH_HEADER_RE.search(line)
            if header:
                row.update(parse_kv_payload(" ".join(f"{k}={v}" for k, v in header.groupdict().items())))
                continue
            match = BENCH_VALUE_RE.match(line)
            if not match:
                continue
            key = BENCH_LABEL_MAP.get(match.group("label").strip())
            if not key:
                continue
            value: Any = coerce_value(match.group("value"))
            if key in {
                "successful_requests",
                "max_request_concurrency",
                "total_input_tokens",
                "total_generated_tokens",
            }:
                try:
                    value = int(float(value))
                except Exception:
                    pass
            row[key] = value
        if any(key in row for key in ("successful_requests", "ttft_mean_ms", "e2el_mean_ms")):
            rows.append(row)
    return rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                keys.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys or ["empty"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def numeric(value: Any) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return 0.0


def summarize_dkv(metrics: list[dict[str, Any]], backends: list[dict[str, Any]]) -> list[dict[str, Any]]:
    event_counts = Counter(str(row.get("event", "")) for row in metrics)
    sums: dict[str, float] = defaultdict(float)
    for row in metrics:
        event = str(row.get("event", "unknown"))
        sums[f"{event}_bytes"] += numeric(row.get("bytes"))
        sums[f"{event}_tokens"] += numeric(row.get("tokens"))
        if event == "radix_match":
            sums["radix_total_tokens"] += numeric(row.get("total_tokens"))
            sums["radix_matched_tokens"] += numeric(row.get("matched_tokens"))
            sums["radix_matched_chunks"] += numeric(row.get("matched_chunks"))
        if event == "load" and str(row.get("ok")) in ("False", "false", "0"):
            sums["load_miss_count"] += 1
        if event == "cache_annotate":
            sums["cache_annotate_prefix_score"] += numeric(row.get("prefix_score"))

    backend = backends[-1].get("backend", "missing") if backends else "missing"
    radix_total = sums.get("radix_total_tokens", 0.0)
    rows = [
        {"metric": "metadata_backend_last", "value": backend},
        {"metric": "metadata_backend_records", "value": len(backends)},
    ]
    for event, count in sorted(event_counts.items()):
        rows.append({"metric": f"{event}_count", "value": count})
    for key, value in sorted(sums.items()):
        rows.append({"metric": key, "value": round(value, 6)})
    annotate_count = event_counts.get("cache_annotate", 0)
    if annotate_count:
        rows.append(
            {
                "metric": "cache_annotate_prefix_score_avg",
                "value": round(
                    sums.get("cache_annotate_prefix_score", 0.0) / annotate_count,
                    6,
                ),
            }
        )
    rows.append(
        {
            "metric": "radix_match_ratio",
            "value": round(sums.get("radix_matched_tokens", 0.0) / radix_total, 6)
            if radix_total > 0
            else "NA",
        }
    )
    return rows


def summarize_block_pool(block_pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not block_pool:
        return [{"metric": "block_pool_records", "value": 0}]
    event_counts = Counter(str(row.get("event", "")) for row in block_pool)
    last = block_pool[-1]
    rows = [{"metric": "block_pool_records", "value": len(block_pool)}]
    for event, count in sorted(event_counts.items()):
        rows.append({"metric": f"block_pool_{event}_count", "value": count})
    for key in (
        "entry_count",
        "active_requests",
        "used_bytes",
        "used_tokens",
        "blocks_tracked",
        "blocks_reused",
        "external_tokens",
        "probe_count",
        "hit_count",
        "miss_count",
        "hit_rate",
        "load_plan_count",
        "store_plan_count",
        "saved_layer_count",
        "loaded_layer_count",
        "release_count",
        "eviction_count",
        "ref_count_total",
        "ref_count_max",
        "fragmentation_ratio",
    ):
        if key in last:
            rows.append({"metric": f"block_pool_last_{key}", "value": last.get(key)})
    return rows


def summarize_cache(cache_metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not cache_metrics:
        return [{"metric": "cache_records", "value": 0}]
    event_counts = Counter(str(row.get("event", "")) for row in cache_metrics)
    layer_counts = Counter(str(row.get("layer", "")) for row in cache_metrics)
    last_by_layer: dict[str, dict[str, Any]] = {}
    for row in cache_metrics:
        layer = str(row.get("layer", "unknown"))
        last_by_layer[layer] = row

    rows = [{"metric": "cache_records", "value": len(cache_metrics)}]
    for event, count in sorted(event_counts.items()):
        rows.append({"metric": f"cache_event_{event}_count", "value": count})
    evicted = [row for row in cache_metrics if str(row.get("event", "")) == "evict"]
    if evicted:
        rows.extend(
            [
                {
                    "metric": "cache_evict_group_hits_avg",
                    "value": round(
                        sum(numeric(row.get("group_hits")) for row in evicted)
                        / len(evicted),
                        6,
                    ),
                },
                {
                    "metric": "cache_evict_group_hits_max",
                    "value": max(numeric(row.get("group_hits")) for row in evicted),
                },
                {
                    "metric": "cache_evict_prefix_score_avg",
                    "value": round(
                        sum(numeric(row.get("prefix_score")) for row in evicted)
                        / len(evicted),
                        6,
                    ),
                },
                {
                    "metric": "cache_evict_prefix_score_max",
                    "value": max(numeric(row.get("prefix_score")) for row in evicted),
                },
                {
                    "metric": "cache_evict_victim_score_avg",
                    "value": round(
                        sum(numeric(row.get("victim_score")) for row in evicted)
                        / len(evicted),
                        6,
                    ),
                },
                {
                    "metric": "cache_evict_victim_score_max",
                    "value": max(numeric(row.get("victim_score")) for row in evicted),
                },
                {
                    "metric": "cache_evict_retained_group_hits_avg",
                    "value": round(
                        sum(numeric(row.get("retained_group_hits_max")) for row in evicted)
                        / len(evicted),
                        6,
                    ),
                },
                {
                    "metric": "cache_evict_retained_group_hits_max",
                    "value": max(
                        numeric(row.get("retained_group_hits_max")) for row in evicted
                    ),
                },
                {
                    "metric": "cache_evict_retained_prefix_score_avg",
                    "value": round(
                        sum(numeric(row.get("retained_prefix_score_max")) for row in evicted)
                        / len(evicted),
                        6,
                    ),
                },
                {
                    "metric": "cache_evict_retained_prefix_score_max",
                    "value": max(
                        numeric(row.get("retained_prefix_score_max")) for row in evicted
                    ),
                },
                {
                    "metric": "cache_evict_retained_score_avg",
                    "value": round(
                        sum(numeric(row.get("retained_score_max")) for row in evicted)
                        / len(evicted),
                        6,
                    ),
                },
                {
                    "metric": "cache_evict_retained_score_max",
                    "value": max(
                        numeric(row.get("retained_score_max")) for row in evicted
                    ),
                },
            ]
        )
    for layer, count in sorted(layer_counts.items()):
        rows.append({"metric": f"cache_layer_{layer}_records", "value": count})
    for layer, row in sorted(last_by_layer.items()):
        prefix = f"cache_last_{layer}"
        for key in (
            "policy",
            "current_bytes",
            "capacity_bytes",
            "hit_count",
            "miss_count",
            "eviction_count",
            "group_count",
            "entry_count",
        ):
            if key in row:
                rows.append({"metric": f"{prefix}_{key}", "value": row.get(key)})
        hits = numeric(row.get("hit_count"))
        misses = numeric(row.get("miss_count"))
        total = hits + misses
        rows.append(
            {
                "metric": f"{prefix}_hit_rate",
                "value": round(hits / total, 6) if total > 0 else "NA",
            }
        )
    return rows


def summarize_phase1_traces(phase1_traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not phase1_traces:
        return [{"metric": "phase1_trace_records", "value": 0}]
    marker_counts = Counter(str(row.get("marker", "")) for row in phase1_traces)
    event_counts = Counter(str(row.get("event", "")) for row in phase1_traces)
    rows = [{"metric": "phase1_trace_records", "value": len(phase1_traces)}]
    for marker, count in sorted(marker_counts.items()):
        rows.append({"metric": f"phase1_marker_{marker}_count", "value": count})
    for event, count in sorted(event_counts.items()):
        rows.append({"metric": f"phase1_event_{event}_count", "value": count})

    remote_rows = [row for row in phase1_traces if row.get("marker") == "remote_write"]
    if remote_rows:
        rows.append(
            {
                "metric": "phase1_remote_write_bytes",
                "value": round(sum(numeric(row.get("bytes")) for row in remote_rows), 6),
            }
        )
        rows.append({"metric": "phase1_remote_write_count", "value": len(remote_rows)})

    radix_rows = [row for row in phase1_traces if row.get("marker") == "radix_profile"]
    if radix_rows:
        rows.append(
            {
                "metric": "phase1_radix_profile_tokens",
                "value": round(sum(numeric(row.get("tokens")) for row in radix_rows), 6),
            }
        )
        rows.append(
            {
                "metric": "phase1_radix_profile_bytes",
                "value": round(sum(numeric(row.get("bytes")) for row in radix_rows), 6),
            }
        )
        for key in ("extract", "serialize", "upload", "total", "elapsed"):
            values = [numeric(row.get(key)) for row in radix_rows if key in row]
            if values:
                rows.append(
                    {
                        "metric": f"phase1_radix_profile_{key}_ms_avg",
                        "value": round(sum(values) / len(values), 6),
                    }
                )

    wait_rows = [row for row in phase1_traces if row.get("marker") == "wait_trace"]
    wait_values = [numeric(row.get("wait_ms")) for row in wait_rows if "wait_ms" in row]
    if wait_values:
        rows.append(
            {
                "metric": "phase1_wait_trace_wait_ms_avg",
                "value": round(sum(wait_values) / len(wait_values), 6),
            }
        )
        rows.append(
            {
                "metric": "phase1_wait_trace_wait_ms_max",
                "value": round(max(wait_values), 6),
            }
        )
    return rows


RESOURCE_NUMERIC_COLS = (
    "gcu_mem_used_mb",
    "gcu_mem_usage_pct",
    "gcu_core_usage_pct",
    "gcu_power_w",
    "mem_used_mb",
    "mem_buffer_mb",
    "mem_cache_mb",
    "kvcache_mb",
    "kvcache_v1_local_mb",
    "kvcache_v1_remote_mb",
)


def _csv_float(value: Any) -> float | None:
    try:
        result = float(value)
    except Exception:
        return None
    if not math.isfinite(result):
        return None
    return result


def summarize_resource_monitors(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    all_values: dict[str, list[float]] = defaultdict(list)
    for path in sorted(root.rglob("resource_monitor_*.csv")):
        values: dict[str, list[float]] = defaultdict(list)
        try:
            with path.open(encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    for col in RESOURCE_NUMERIC_COLS:
                        value = _csv_float(row.get(col))
                        if value is None:
                            continue
                        values[col].append(value)
                        all_values[col].append(value)
        except Exception:
            continue
        if not values:
            continue
        summary: dict[str, Any] = {"source": str(path.relative_to(root))}
        sample_count = max((len(items) for items in values.values()), default=0)
        summary["sample_count"] = sample_count
        for col, items in sorted(values.items()):
            if not items:
                continue
            summary[f"{col}_mean"] = round(sum(items) / len(items), 6)
            summary[f"{col}_max"] = round(max(items), 6)
        rows.append(summary)

    if all_values:
        summary = {"source": "all", "sample_count": max(len(items) for items in all_values.values())}
        for col, items in sorted(all_values.items()):
            if not items:
                continue
            summary[f"{col}_mean"] = round(sum(items) / len(items), 6)
            summary[f"{col}_max"] = round(max(items), 6)
        rows.insert(0, summary)
    return rows or [{"source": "missing", "sample_count": 0}]


def try_plot(
    root: Path,
    out_dir: Path,
    metrics: list[dict[str, Any]],
    block_pool: list[dict[str, Any]],
    cache_metrics: list[dict[str, Any]],
    benchmark_rows: list[dict[str, Any]],
) -> None:
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
    except Exception:
        return

    summary_paths = list(root.rglob("summary.csv"))
    if summary_paths:
        frames = []
        for path in summary_paths:
            try:
                df = pd.read_csv(path)
            except Exception:
                continue
            df["summary_source"] = str(path.relative_to(root))
            frames.append(df)
        if frames:
            all_summary = pd.concat(frames, ignore_index=True)
            all_summary.to_csv(out_dir / "all_summary.csv", index=False)
            focus = all_summary[
                all_summary["metric"].isin(
                    ["ttft_mean_ms", "tpot_mean_ms", "itl_mean_ms", "e2el_mean_ms"]
                )
            ].copy()
            if not focus.empty:
                focus["cold"] = pd.to_numeric(focus["cold"], errors="coerce")
                focus["hot"] = pd.to_numeric(focus["hot"], errors="coerce")
                fig, ax = plt.subplots(figsize=(12, 5))
                for metric, sub in focus.groupby("metric"):
                    ax.plot(sub["exp"], sub["hot"], marker="o", label=f"{metric} hot")
                ax.set_title("Serving Latency Metrics")
                ax.set_ylabel("ms")
                ax.tick_params(axis="x", rotation=35)
                ax.legend()
                fig.tight_layout()
                fig.savefig(out_dir / "serving_latency_metrics.png", dpi=200)
                plt.close(fig)

    if benchmark_rows:
        bench = pd.DataFrame(benchmark_rows)
        bench.to_csv(out_dir / "benchmark_summary_pandas.csv", index=False)
        metrics_to_plot = [
            ("ttft_mean_ms", "TTFT mean (ms)"),
            ("tpot_mean_ms", "TPOT mean (ms)"),
            ("itl_mean_ms", "ITL mean (ms)"),
            ("e2el_mean_ms", "E2EL mean (ms)"),
        ]
        available = [item for item in metrics_to_plot if item[0] in bench.columns]
        if available:
            phase_order = {phase: idx for idx, phase in enumerate(bench["phase"].tolist())}
            bench = bench.sort_values(
                by="phase",
                key=lambda s: s.map(lambda value: phase_order.get(value, 999)),
            )
            fig, axes = plt.subplots(2, 2, figsize=(12, 7))
            axes_flat = axes.ravel()
            for ax, (col, title) in zip(axes_flat, available):
                values = pd.to_numeric(bench[col], errors="coerce")
                ax.plot(bench["phase"], values, marker="o", linewidth=2)
                ax.set_title(title)
                ax.set_ylabel("ms")
                ax.tick_params(axis="x", rotation=25)
                ax.grid(True, alpha=0.25)
            for ax in axes_flat[len(available) :]:
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(out_dir / "benchmark_latency_four_panel.png", dpi=200)
            plt.close(fig)

    monitor_paths = list(root.rglob("resource_monitor_*.csv"))
    if monitor_paths:
        frames = []
        for path in monitor_paths:
            try:
                df = pd.read_csv(path)
            except Exception:
                continue
            df["monitor_source"] = str(path.relative_to(root))
            frames.append(df)
        if frames:
            monitor = pd.concat(frames, ignore_index=True)
            monitor.to_csv(out_dir / "all_resource_monitor.csv", index=False)
            cols = [
                "gcu_mem_used_mb",
                "gcu_core_usage_pct",
                "gcu_power_w",
                "mem_used_mb",
                "mem_cache_mb",
                "kvcache_mb",
                "kvcache_v1_remote_mb",
            ]
            available = [c for c in cols if c in monitor.columns]
            if available:
                fig, axes = plt.subplots(len(available), 1, figsize=(12, 2.7 * len(available)))
                if len(available) == 1:
                    axes = [axes]
                for ax, col in zip(axes, available):
                    ax.plot(pd.to_numeric(monitor[col], errors="coerce").reset_index(drop=True))
                    ax.set_title(col)
                fig.tight_layout()
                fig.savefig(out_dir / "resource_overview.png", dpi=200)
                plt.close(fig)

    if metrics:
        df = pd.DataFrame(metrics)
        df.to_csv(out_dir / "dkv_metrics_pandas.csv", index=False)
        fig, ax = plt.subplots(figsize=(10, 4))
        df["event"].value_counts().sort_index().plot(kind="bar", ax=ax)
        ax.set_title("DKV Metric Event Counts")
        ax.set_ylabel("count")
        fig.tight_layout()
        fig.savefig(out_dir / "dkv_event_counts.png", dpi=200)
        plt.close(fig)

    if block_pool:
        df = pd.DataFrame(block_pool)
        df.to_csv(out_dir / "block_pool_metrics_pandas.csv", index=False)
        numeric_cols = [
            "entry_count",
            "active_requests",
            "used_bytes",
            "used_tokens",
            "blocks_reused",
            "hit_rate",
            "fragmentation_ratio",
            "eviction_count",
        ]
        available = [col for col in numeric_cols if col in df.columns]
        if available:
            fig, axes = plt.subplots(len(available), 1, figsize=(12, 2.5 * len(available)))
            if len(available) == 1:
                axes = [axes]
            for ax, col in zip(axes, available):
                ax.plot(pd.to_numeric(df[col], errors="coerce").reset_index(drop=True))
                ax.set_title(f"block_pool_{col}")
            fig.tight_layout()
            fig.savefig(out_dir / "block_pool_overview.png", dpi=200)
            plt.close(fig)

    if cache_metrics:
        df = pd.DataFrame(cache_metrics)
        df.to_csv(out_dir / "cache_metrics_pandas.csv", index=False)
        fig, axes = plt.subplots(2, 1, figsize=(12, 7))
        df["event"].value_counts().sort_index().plot(kind="bar", ax=axes[0])
        axes[0].set_title("DKV Cache Event Counts")
        axes[0].set_ylabel("count")
        if "current_bytes" in df.columns:
            for layer, sub in df.groupby("layer"):
                values = pd.to_numeric(sub["current_bytes"], errors="coerce").reset_index(drop=True)
                axes[1].plot(values, marker="o", linewidth=1, label=str(layer))
            axes[1].set_title("DKV Cache Current Bytes")
            axes[1].set_ylabel("bytes")
            axes[1].legend()
        else:
            axes[1].axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / "cache_overview.png", dpi=200)
        plt.close(fig)

        evicted = df[df["event"].astype(str) == "evict"].copy()
        contrast_cols = [
            "group_hits",
            "retained_group_hits_max",
            "prefix_score",
            "retained_prefix_score_max",
            "victim_score",
            "retained_score_max",
        ]
        available = [col for col in contrast_cols if col in evicted.columns]
        if not evicted.empty and available:
            means = {
                col: pd.to_numeric(evicted[col], errors="coerce").fillna(0).mean()
                for col in available
            }
            labels = [
                ("group_hits", "victim hits"),
                ("retained_group_hits_max", "retained hits max"),
                ("prefix_score", "victim prefix"),
                ("retained_prefix_score_max", "retained prefix max"),
                ("victim_score", "victim score"),
                ("retained_score_max", "retained score max"),
            ]
            plot_labels = [label for col, label in labels if col in means]
            plot_values = [means[col] for col, _label in labels if col in means]
            fig, ax = plt.subplots(figsize=(11, 4.5))
            ax.bar(plot_labels, plot_values)
            ax.set_title("Cache Eviction Victim vs Retained Contrast")
            ax.set_ylabel("mean value")
            ax.tick_params(axis="x", rotation=25)
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            fig.savefig(out_dir / "cache_evict_victim_retained_contrast.png", dpi=200)
            plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path, nargs="?")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    input_dir = args.input_dir or args.result_dir
    if input_dir is None:
        parser.error("result_dir or --input-dir is required")
    root = input_dir.resolve()
    out_arg = args.output_dir or args.out_dir
    out_dir = out_arg.resolve() if out_arg else root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics, backends, block_pool, cache_metrics, phase1_traces = collect_log_metrics(root)
    benchmark_rows = parse_benchmark_logs(root)
    resource_rows = summarize_resource_monitors(root)
    write_rows(out_dir / "dkv_metrics.csv", metrics)
    write_rows(out_dir / "metadata_backend.csv", backends)
    write_rows(out_dir / "block_pool_metrics.csv", block_pool)
    write_rows(out_dir / "cache_metrics.csv", cache_metrics)
    write_rows(out_dir / "phase1_trace_metrics.csv", phase1_traces)
    write_rows(out_dir / "benchmark_summary.csv", benchmark_rows)
    write_rows(out_dir / "resource_summary.csv", resource_rows)
    write_rows(out_dir / "dkv_summary.csv", summarize_dkv(metrics, backends))
    write_rows(out_dir / "block_pool_summary.csv", summarize_block_pool(block_pool))
    write_rows(out_dir / "cache_summary.csv", summarize_cache(cache_metrics))
    write_rows(out_dir / "phase1_trace_summary.csv", summarize_phase1_traces(phase1_traces))
    try_plot(root, out_dir, metrics, block_pool, cache_metrics, benchmark_rows)

    print(f"analysis_dir={out_dir}")
    print(f"dkv_metrics={len(metrics)}")
    print(f"block_pool_metrics={len(block_pool)}")
    print(f"cache_metrics={len(cache_metrics)}")
    print(f"phase1_trace_metrics={len(phase1_traces)}")
    print(f"benchmark_logs={len(benchmark_rows)}")
    print(f"resource_summaries={len(resource_rows)}")
    print(f"metadata_backend_records={len(backends)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
