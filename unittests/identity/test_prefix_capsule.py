import unittest

from distributed_kv_manager.identity.prefix_capsule import PrefixCapsule


class PrefixCapsuleTests(unittest.TestCase):
    def test_capsule_id_is_stable_under_whitespace_and_empty_fields(self):
        a = PrefixCapsule(
            model_id=" model-a ",
            tokenizer_id="tok-a",
            kv_schema_version="v1",
            cache_salt="salt",
            adapter_id="",
            prompt_template_version="tmpl-v1",
            retrieval_corpus_version="corpus-v1",
            multimodal_signature=["img:1", None],
            schema_version=2,
        )
        b = PrefixCapsule(
            model_id="model-a",
            tokenizer_id="tok-a",
            kv_schema_version="v1",
            cache_salt="salt",
            adapter_id=None,
            prompt_template_version="tmpl-v1",
            retrieval_corpus_version="corpus-v1",
            multimodal_signature=["img:1"],
            schema_version=2,
        )

        self.assertEqual(a.capsule_id(), b.capsule_id())

    def test_capsule_id_changes_when_hard_identity_changes(self):
        base = PrefixCapsule(
            model_id="model-a",
            tokenizer_id="tok-a",
            kv_schema_version="v1",
            cache_salt="salt",
            prompt_template_version="tmpl-v1",
            retrieval_corpus_version="corpus-v1",
            multimodal_signature=["img:1"],
            schema_version=2,
        )
        changed = PrefixCapsule(
            model_id="model-a",
            tokenizer_id="tok-a",
            kv_schema_version="v1",
            cache_salt="salt",
            adapter_id="lora-1",
            prompt_template_version="tmpl-v1",
            retrieval_corpus_version="corpus-v1",
            multimodal_signature=["img:1"],
            schema_version=2,
        )

        self.assertNotEqual(base.capsule_id(), changed.capsule_id())

    def test_snapshot_is_metadata_friendly(self):
        capsule = PrefixCapsule(
            model_id="model-a",
            tokenizer_id="tok-a",
            multimodal_signature=["img:1", "img:2"],
            schema_version=3,
        )

        snapshot = capsule.snapshot()
        payload = snapshot.to_metadata_dict()

        self.assertEqual(payload["schema_version"], 3)
        self.assertEqual(payload["multimodal_signature"], ["img:1", "img:2"])
        self.assertEqual(payload["capsule_id"], capsule.capsule_id())


if __name__ == "__main__":
    unittest.main()
