ARG BASE_IMAGE=qic_ubuntu_2404_gcc13_1.1.2:3.6.20260124
FROM ${BASE_IMAGE}

ARG PIP_INDEX_URL=https://pypi.org/simple
ARG PIP_TRUSTED_HOST=pypi.org
ARG ETCD_VERSION=v3.6.4
ARG ETCD_URL=https://github.com/etcd-io/etcd/releases/download/v3.6.4/etcd-v3.6.4-linux-amd64.tar.gz

LABEL org.opencontainers.image.title="Distributed KV Manager for Enflame L600" \
      org.opencontainers.image.description="vLLM-GCU 0.11 external KV cache connector with fixed-1024, S8, p0 and r50 defaults" \
      org.opencontainers.image.version="0.11.0-s8-r50"

WORKDIR /workspace/l600/distributed-kv-manager

COPY pyproject.toml ./pyproject.toml
COPY distributed_kv_manager ./distributed_kv_manager
COPY configs/l600 ./configs/l600
COPY packaging/l600/image-scripts /workspace/l600/scripts

RUN set -eux \
    && if ! command -v etcd >/dev/null 2>&1 || ! command -v etcdctl >/dev/null 2>&1; then \
        etcd_tarball=/tmp/etcd-linux-amd64.tar.gz; \
        if command -v wget >/dev/null 2>&1; then \
            wget -q -O "${etcd_tarball}" "${ETCD_URL}"; \
        elif command -v curl >/dev/null 2>&1; then \
            curl -fsSL -o "${etcd_tarball}" "${ETCD_URL}"; \
        else \
            python3.12 -c "import urllib.request; urllib.request.urlretrieve('${ETCD_URL}', '${etcd_tarball}')"; \
        fi; \
        mkdir -p /tmp/etcd /usr/local/bin; \
        tar -xzf "${etcd_tarball}" -C /tmp/etcd --strip-components=1; \
        install -m 0755 /tmp/etcd/etcd /usr/local/bin/etcd; \
        install -m 0755 /tmp/etcd/etcdctl /usr/local/bin/etcdctl; \
        rm -rf /tmp/etcd "${etcd_tarball}"; \
    fi \
    && if ! python3.12 -c "import etcd3" >/dev/null 2>&1; then \
        python3.12 -m pip install --break-system-packages --no-cache-dir \
            --index-url "${PIP_INDEX_URL}" \
            --trusted-host "${PIP_TRUSTED_HOST}" \
            "protobuf>=3.19.0,<3.21" "etcd3==0.12.0"; \
    fi \
    && python3.12 -m pip install --break-system-packages --force-reinstall \
        --no-deps --no-build-isolation /workspace/l600/distributed-kv-manager \
    && chmod +x /workspace/l600/scripts/*.sh /workspace/l600/scripts/*.py \
    && python3.12 -m json.tool \
        /workspace/l600/distributed-kv-manager/configs/l600/config_l600_dkv_s8_r50.json >/dev/null \
    && mkdir -p /kvcache /kvcache_v1/local /kvcache_v1/remote /models /workspace/results

ENV PYTHONPATH=/workspace/l600/distributed-kv-manager
ENV MODEL_PATH=/models/Qwen2.5-7B-Instruct-128K-yarn
ENV DKV_CONFIG_PATH=/workspace/l600/distributed-kv-manager/configs/l600/config_l600_dkv_s8_r50.json
ENV GPU_MEMORY_UTILIZATION=0.40
ENV MAX_MODEL_LEN=131072
ENV MAX_NUM_BATCHED_TOKENS=16384
ENV MAX_NUM_SEQS=1
ENV DKV_AUTO_INJECT=0
ENV DKV_APC=0

CMD ["bash", "/workspace/l600/scripts/run_dkv_service.sh"]

