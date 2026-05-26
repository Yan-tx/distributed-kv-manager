FROM vllm/vllm-openai:v0.21.0-cu129

ENV DEBIAN_FRONTEND=noninteractive \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_LOGGING_LEVEL=INFO \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/dkv:/opt/as13000/scripts

WORKDIR /opt/dkv

COPY dkv/ /opt/dkv/
COPY scripts/ /opt/as13000/scripts/
COPY data/ /opt/as13000/data/
COPY prompts/ /opt/as13000/prompts/
COPY README_AS13000.md /opt/as13000/README_AS13000.md

RUN chmod +x /opt/as13000/scripts/*.sh && \
    python3 -m py_compile /opt/as13000/scripts/bench_longbenchv2_sample.py \
      /opt/as13000/scripts/summarize_as13000_results.py

WORKDIR /opt/as13000
ENTRYPOINT ["/opt/as13000/scripts/run_as13000_experiment.sh"]
