__all__ = [
    "V1KVEngineImpl",
    "init_v1_engine",
    "destroy_v1_engine",
]


def __getattr__(name: str):
    if name in __all__:
        from .v1_engine import V1KVEngineImpl, destroy_v1_engine, init_v1_engine

        values = {
            "V1KVEngineImpl": V1KVEngineImpl,
            "init_v1_engine": init_v1_engine,
            "destroy_v1_engine": destroy_v1_engine,
        }
        return values[name]
    raise AttributeError(name)
