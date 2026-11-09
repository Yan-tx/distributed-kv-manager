#!/usr/bin/env bash
set -euo pipefail

ETCD_BIN="${ETCD_BIN:-etcd}"
ETCDCTL_BIN="${ETCDCTL_BIN:-etcdctl}"
ETCD_ENDPOINT="${ETCD_ENDPOINT:-http://127.0.0.1:2379}"
ETCD_LISTEN_CLIENT_URLS="${ETCD_LISTEN_CLIENT_URLS:-${ETCD_ENDPOINT}}"
ETCD_ADVERTISE_CLIENT_URLS="${ETCD_ADVERTISE_CLIENT_URLS:-${ETCD_ENDPOINT}}"
ETCD_LISTEN_PEER_URLS="${ETCD_LISTEN_PEER_URLS:-http://127.0.0.1:2380}"
ETCD_INITIAL_ADVERTISE_PEER_URLS="${ETCD_INITIAL_ADVERTISE_PEER_URLS:-http://127.0.0.1:2380}"
ETCD_NAME="${ETCD_NAME:-l600-dkv-etcd}"
ETCD_DATA_DIR="${ETCD_DATA_DIR:-/kvcache_v1/etcd}"
ETCD_LOG_FILE="${ETCD_LOG_FILE:-/kvcache_v1/etcd.log}"
ETCD_START_TIMEOUT_SEC="${ETCD_START_TIMEOUT_SEC:-30}"

export ETCDCTL_API="${ETCDCTL_API:-3}"

command -v "${ETCD_BIN}" >/dev/null || { echo "ERROR: etcd not found" >&2; exit 1; }
command -v "${ETCDCTL_BIN}" >/dev/null || { echo "ERROR: etcdctl not found" >&2; exit 1; }

if "${ETCDCTL_BIN}" --endpoints="${ETCD_ENDPOINT}" endpoint health >/dev/null 2>&1; then
  echo "local etcd already healthy at ${ETCD_ENDPOINT}"
  exit 0
fi

mkdir -p "${ETCD_DATA_DIR}" "$(dirname "${ETCD_LOG_FILE}")"
env \
  -u ETCD_ENDPOINT \
  -u ETCD_DATA_DIR \
  -u ETCD_LOG_FILE \
  -u ETCD_LISTEN_CLIENT_URLS \
  -u ETCD_ADVERTISE_CLIENT_URLS \
  -u ETCD_LISTEN_PEER_URLS \
  -u ETCD_INITIAL_ADVERTISE_PEER_URLS \
  -u ETCD_NAME \
  -u ETCD_INITIAL_CLUSTER \
  -u ETCD_INITIAL_CLUSTER_STATE \
  -u ETCDCTL_API \
  "${ETCD_BIN}" \
  --name "${ETCD_NAME}" \
  --data-dir "${ETCD_DATA_DIR}" \
  --listen-client-urls "${ETCD_LISTEN_CLIENT_URLS}" \
  --advertise-client-urls "${ETCD_ADVERTISE_CLIENT_URLS}" \
  --listen-peer-urls "${ETCD_LISTEN_PEER_URLS}" \
  --initial-advertise-peer-urls "${ETCD_INITIAL_ADVERTISE_PEER_URLS}" \
  --initial-cluster "${ETCD_NAME}=${ETCD_INITIAL_ADVERTISE_PEER_URLS}" \
  --initial-cluster-state new \
  >>"${ETCD_LOG_FILE}" 2>&1 &

echo "$!" > "${ETCD_DATA_DIR}/etcd.pid"
deadline=$((SECONDS + ETCD_START_TIMEOUT_SEC))
while (( SECONDS < deadline )); do
  if "${ETCDCTL_BIN}" --endpoints="${ETCD_ENDPOINT}" endpoint health >/dev/null 2>&1; then
    echo "local etcd started at ${ETCD_ENDPOINT}"
    exit 0
  fi
  sleep 1
done

echo "ERROR: local etcd did not become healthy at ${ETCD_ENDPOINT}" >&2
tail -n 80 "${ETCD_LOG_FILE}" >&2 || true
exit 1
