import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def class_methods(path: Path, class_name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.name
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    return set()


def class_base_names(path: Path, class_name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            bases: set[str] = set()
            for base in node.bases:
                if isinstance(base, ast.Name):
                    bases.add(base.id)
                elif isinstance(base, ast.Attribute):
                    bases.add(base.attr)
            return bases
    return set()


def test_v1_engine_exposes_take_events_fallback():
    path = ROOT / "distributed_kv_manager/engine/v1/v1_engine.py"
    assert "take_events" in class_methods(path, "V1KVEngineImpl")


def test_connector_class_exposes_take_events():
    path = ROOT / "distributed_kv_manager/vllm_adapter/dkv_offloading_connector_v1.py"
    assert "take_events" in class_methods(path, "DKVOffloadingConnector")


def test_connector_module_exports_engine_connector_name():
    path = ROOT / "distributed_kv_manager/vllm_adapter/dkv_offloading_connector_v1.py"
    assert "DKVOffloadingConnector" in class_base_names(path, "DKVEngineConnectorV1")
