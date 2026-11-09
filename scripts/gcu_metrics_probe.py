#!/usr/bin/env python3
"""Probe Enflame GCU metrics from Prometheus exposition text."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
import urllib.request
from typing import Iterable


METRIC_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$"
)
LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')

CSV_FIELD_ORDER = (
    "gcu_mem_used_mb",
    "gcu_mem_total_mb",
    "gcu_mem_usage_pct",
    "gcu_power_w",
    "gcu_power_usage_pct",
    "gcu_core_usage_pct",
    "gcu_temp_c",
    "gcu_health",
    "gcu_clock_mhz",
)


def parse_labels(raw: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    for key, value in LABEL_RE.findall(raw or ""):
        labels[key] = bytes(value, "utf-8").decode("unicode_escape")
    return labels


def iter_metric_samples(text: str) -> Iterable[tuple[str, dict[str, str], float]]:
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = METRIC_LINE_RE.match(line)
        if not match:
            continue
        metric_name, raw_labels, raw_value = match.groups()
        yield metric_name, parse_labels(raw_labels or ""), float(raw_value)


def normalize_usage_pct(value: float | None) -> float | None:
    if value is None or value < 0:
        return None
    if value <= 1.0:
        return value * 100.0
    return value


def bytes_to_mb(value: float | None) -> float | None:
    if value is None or value < 0:
        return None
    return value / (1024.0 * 1024.0)


def sample_matches(labels: dict[str, str], selector: dict[str, str]) -> bool:
    for key, value in selector.items():
        if labels.get(key) != value:
            return False
    return True


def first_metric_value(
    samples: list[tuple[str, dict[str, str], float]],
    metric_names: tuple[str, ...],
    selector: dict[str, str],
) -> float | None:
    for metric_name in metric_names:
        for name, labels, value in samples:
            if name != metric_name:
                continue
            if not sample_matches(labels, selector):
                continue
            if value < 0:
                continue
            return value
    return None


def scrape_gcu_metrics_from_text(
    text: str,
    minor_number: str | None = None,
    uuid: str | None = None,
) -> dict[str, float | str | None]:
    samples = list(iter_metric_samples(text))
    selector: dict[str, str] = {}
    if minor_number is not None:
        selector["minor_number"] = str(minor_number)
    if uuid is not None:
        selector["uuid"] = uuid

    mem_total_bytes = first_metric_value(
        samples, ("enflame_gcu_memory_total_bytes",), selector
    )
    mem_used_bytes = first_metric_value(
        samples, ("enflame_gcu_memory_used_bytes",), selector
    )
    mem_usage_ratio = first_metric_value(samples, ("enflame_gcu_memory_usage",), selector)
    power_w = first_metric_value(samples, ("enflame_gcu_power_consumption",), selector)
    power_usage_pct = first_metric_value(samples, ("enflame_gcu_power_usage",), selector)
    core_usage_pct = first_metric_value(
        samples,
        (
            "enflame_gcu_usage",
            "enflame_gcu_sip_usage",
            "enflame_gcu_cluster_usage",
        ),
        selector,
    )
    temp_c = first_metric_value(
        samples,
        ("enflame_gcu_temperature", "enflame_gcu_temperatures"),
        selector,
    )
    health = first_metric_value(samples, ("enflame_gcu_health",), selector)
    clock_mhz = first_metric_value(samples, ("enflame_gcu_clock",), selector)

    return {
        "minor_number": None if minor_number is None else str(minor_number),
        "uuid": uuid,
        "gcu_mem_used_mb": bytes_to_mb(mem_used_bytes),
        "gcu_mem_total_mb": bytes_to_mb(mem_total_bytes),
        "gcu_mem_usage_pct": normalize_usage_pct(mem_usage_ratio),
        "gcu_power_w": power_w,
        "gcu_power_usage_pct": normalize_usage_pct(power_usage_pct),
        "gcu_core_usage_pct": normalize_usage_pct(core_usage_pct),
        "gcu_temp_c": temp_c,
        "gcu_health": health,
        "gcu_clock_mhz": clock_mhz,
    }


def format_scalar(value: object) -> str:
    if value is None:
        return "nan"
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if value.is_integer():
            return str(int(value))
        return repr(value)
    return str(value)


def format_metrics_csv(metrics: dict[str, float | str | None]) -> str:
    return ",".join(format_scalar(metrics.get(field)) for field in CSV_FIELD_ORDER)


def fetch_metrics_text(url: str, timeout_sec: float) -> str:
    with urllib.request.urlopen(url, timeout=timeout_sec) as response:
        return response.read().decode("utf-8", errors="replace")


def load_metrics_text(args: argparse.Namespace) -> str:
    if args.metrics_file:
        return pathlib.Path(args.metrics_file).read_text(encoding="utf-8", errors="replace")
    if args.metrics_url:
        return fetch_metrics_text(args.metrics_url, args.timeout)
    return sys.stdin.read()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-url", help="Prometheus metrics endpoint URL")
    parser.add_argument("--metrics-file", help="Local metrics text file")
    parser.add_argument("--minor-number", help="Filter by GCU minor number")
    parser.add_argument("--uuid", help="Filter by GCU UUID")
    parser.add_argument(
        "--format",
        choices=("csv", "json"),
        default="csv",
        help="Output format",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="HTTP timeout in seconds when fetching metrics URL",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    text = load_metrics_text(args)
    metrics = scrape_gcu_metrics_from_text(
        text,
        minor_number=args.minor_number,
        uuid=args.uuid,
    )

    if args.format == "json":
        print(json.dumps(metrics, ensure_ascii=True, sort_keys=True))
    else:
        print(format_metrics_csv(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
