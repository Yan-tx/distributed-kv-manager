#!/usr/bin/env python3.12
from __future__ import annotations

import argparse

from vllm.benchmarks import serve


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the vLLM serving benchmark")
    serve.add_cli_args(parser)
    serve.main(parser.parse_args())


if __name__ == "__main__":
    main()
