from __future__ import annotations

import logging
import sys
import types
from typing import Iterable


def install_vllm_import_stubs() -> None:
    """Install small vLLM module stubs for unit tests that touch connector code.

    These acceptance-style unit tests exercise DKV control-flow helpers without
    requiring a full vLLM installation in the local Python environment.
    """

    modules = {
        "vllm": types.ModuleType("vllm"),
        "vllm.logger": types.ModuleType("vllm.logger"),
        "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.core": types.ModuleType("vllm.v1.core"),
        "vllm.v1.core.sched": types.ModuleType("vllm.v1.core.sched"),
        "vllm.v1.core.sched.output": types.ModuleType("vllm.v1.core.sched.output"),
    }
    modules["vllm.logger"].init_logger = lambda name: logging.getLogger(name)
    modules["vllm.v1.core.sched.output"].SchedulerOutput = type(
        "SchedulerOutput", (), {}
    )
    for name, module in modules.items():
        sys.modules.setdefault(name, module)


def print_case_report(
    *,
    case_id: str,
    feature_name: str,
    title: str,
    objective: str,
    setup: Iterable[str],
    steps: Iterable[str],
    observations: Iterable[str],
    verdict: str,
) -> None:
    line = "=" * 88
    print(f"\n{line}")
    print(f"功能测试项：**{feature_name}**")
    print(f"[{case_id}] {title}")
    print("-" * 88)
    print(f"验证目标：{objective}")
    print("输入配置：")
    for item in setup:
        print(f"  - {item}")
    print("执行步骤：")
    for idx, item in enumerate(steps, 1):
        print(f"  {idx}. {item}")
    print("观测结果：")
    for item in observations:
        print(f"  - {item}")
    print(f"判定结论：{verdict}")
    print(line)
