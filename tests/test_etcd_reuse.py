from types import SimpleNamespace

import pytest
from test_dkv_radix_baseline import engine  # noqa: F401


class Fake:
    transactions = SimpleNamespace(put=lambda k, v: (k, v), get=lambda k: k)

    def __init__(self):
        self.probes = self.txns = 0
        self.up = True
        self.fail_write = None

    def status(self):
        self.probes += 1
        if not self.up:
            raise OSError()

    def transaction(self, compare, success, failure):
        self.txns += 1
        assert not compare and not failure
        if self.fail_write == 'exception':
            raise TimeoutError()
        if self.fail_write == 'rejected':
            return False, []
        return True, [[] for op in success]


@pytest.fixture
def manager(engine, monkeypatch):
    with engine():
        from distributed_kv_manager.metadata import etcd
        def make(n=1, reuse=True):
            pool = []
            def connect(**kw):
                client = Fake()
                pool.append(client)
                return client
            monkeypatch.setattr(etcd, "etcd3", SimpleNamespace(client=connect))
            m = etcd.KVMetadataManager(["host:"+str(i) for i in range(n)])
            m.connection_pool.reuse_single_endpoint = reuse
            m.batch_reads = True
            return m, pool
        yield make


@pytest.mark.parametrize('reuse', [False, True])
def test_operation_counts(manager, reuse):
    m, (client,) = manager(reuse=reuse)
    assert client.probes == 1
    m.put_raw_transaction([('abc', b'v')])
    assert m._read_transaction(['foo', 'bar']) == [None, None]
    assert client.txns == 2 and client.probes == (1 if reuse else 3)
    assert m.connection_pool.get_connection() is client
    assert client.probes == (2 if reuse else 4)


@pytest.mark.parametrize('failure', ['exception', 'rejected'])
def test_failed_transaction_invalidates_without_replay(manager, failure):
    m, (client,) = manager()
    client.fail_write = failure
    with pytest.raises((TimeoutError, RuntimeError)):
        m.put_raw_transaction([('abc', b'data')])
    assert client.txns == 1 and client.probes == 1
    client.fail_write = None
    m.put_raw_transaction([('abc', b'data')])
    assert client.txns == 2 and client.probes == 2
    m.put_raw_transaction([('abc', b'data')])
    assert client.txns == 3 and client.probes == 2


def test_reconnect(manager):
    m, clients = manager()
    old = clients[0]
    old.fail_write = 'exception'
    old.up = False
    assert m._read_transaction(['a', 'b']) is None
    m.put_raw_transaction([('abc', b'data')])
    assert len(clients) == 2 and clients[1].txns == 1 and old.txns == 1
    m.connection_pool.report_failure(old)
    count = clients[1].probes
    assert m._read_transaction(['a', 'b']) == [None, None]
    assert clients[1].probes == count


def test_multiple_endpoints(manager):
    m, clients = manager(n=2)
    assert m._read_transaction(['a', 'b']) is None
    assert m.connection_pool.get_connection(transaction=True) is clients[0]
    assert clients[0].probes == 2
    with pytest.raises(ValueError):
        m.put_raw_transaction([('abc', b'v')])


def test_local_unchanged(engine):
    with engine(v1_reuse_etcd_client=True, v1_batch_publish=True) as (core, _):
        m = core._v1_meta._manager
        assert not m.connection_pool.reuse_single_endpoint
