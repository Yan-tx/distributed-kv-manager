"""Host-side startup cache tests. No GPU is required."""
import concurrent.futures
import time
import pytest
from boot_cache import configure
from distributed_kv_manager.engine.v1 import sm80_artifact as cache
from distributed_kv_manager.engine.v1 import dense_sm80


def test_concurrent_publish_once(tmp_path):
    def builder(path):
        calls.append(path)
        path.write_bytes(b'part')
        time.sleep(.05)
        path.write_bytes(b'whole')
    calls=[]
    def reader(_):
        path,status=cache.materialize(tmp_path,"key",builder)
        return path.read_bytes(),status
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(reader,range(12)))
    assert all(b==b'whole' for b,_ in rows)
    assert len(calls)==1 and sum(s=='built' for _,s in rows)==1
    assert reader(0)[1]=='hit'


def test_corruption_and_wrong_key(tmp_path):
    make=lambda f: f.write_bytes(b'kernel')
    lib,state=cache.materialize(tmp_path,'first',make)
    assert state=='built'
    lib.chmod(0o600)
    lib.write_bytes(b'bad')
    assert cache.materialize(tmp_path,'first',make)[1]=='built'
    assert lib.read_bytes()==b'kernel'
    assert cache.materialize(tmp_path,'second',make)[1]=='built'
    lib.unlink()
    lib.symlink_to(tmp_path/'second.so')
    assert cache.materialize(tmp_path,'first',make)[1]=='built'
    assert not lib.is_symlink()


def test_no_stale_marker_after_failed_build(tmp_path):
    def fail(f):
        f.write_bytes(b'incomplete')
        raise RuntimeError("expected")
    with pytest.raises(RuntimeError):
        cache.materialize(tmp_path,'x',fail)
    assert not list(tmp_path.glob('*.sha256'))
    assert not list(tmp_path.glob('*.so'))
    assert not list(tmp_path.glob('.build-*'))


def test_identity_includes_local_templates(tmp_path):
    for name in ('include/flashinfer','cccl/libcudacxx/include'):
        (tmp_path/name).mkdir(parents=True)
    source=tmp_path/'test.cu'
    header=tmp_path/'include/flashinfer/sample.cuh'
    source.write_text('a')
    header.write_text('1')
    def key(c='compiler',f=('arg',)):
        return cache.fingerprint(tmp_path,c,source,f)
    keys=[key(),key('other'),key(f=('different',))]
    header.write_text('2')
    keys.append(key())
    source.write_text('b')
    keys.append(key())
    assert len(set(keys))==len(keys)==5


def test_opt_in_directory(tmp_path):
    env={}
    configure(env)
    assert not env
    with pytest.raises(ValueError):configure(env,'relative')
    path=tmp_path/'custom'
    env['VLLM_CACHE_ROOT']='original'
    configure(env,path)
    assert env['VLLM_CACHE_ROOT']=='original'
    assert env['TRITON_CACHE_DIR']==str(path/'triton')
    assert env['DKV_SM80_CACHE_DIR']==str(path/'sm80')
    path.chmod(0o777)
    with pytest.raises(PermissionError):configure({},path)
    with pytest.raises(PermissionError):
        cache.materialize(path,'example',lambda f: f.write_bytes(b'x'))


def test_overlap_and_failure_policy(monkeypatch):
    def fail():
        raise RuntimeError('missing compiler')
    monkeypatch.setattr(cache,'prepare',fail)
    pending=cache.start()
    with pytest.raises(RuntimeError,match='missing compiler'):
        pending.result(timeout=5)
    monkeypatch.setattr(dense_sm80,'build',lambda p:p.result())
    assert dense_sm80.initialize('off',pending) is None
    assert dense_sm80.initialize('auto',pending) is None
    with pytest.raises(RuntimeError,match='missing compiler'):
        dense_sm80.initialize('require',pending)
