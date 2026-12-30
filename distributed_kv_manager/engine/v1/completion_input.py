"""Fast paths for plain token completions in the isolated vLLM 0.26 API.

Keep all of the model validators and the original OpenAI model. Specialize
only the first union member list[int >= 0]. Any mismatch, nested input,
coercion, invalid token or unsupported schema uses the installed validator.
"""
from contextvars import ContextVar
from functools import wraps
import os
import time

from . import token_scan, prompt_dispatch

active = ContextVar('dkv_single_completion', default=False)
counts = {'validated': 0, 'direct': 0, 'maximum': 0}


def _hit(name):
    counts[name] += 1
    n = counts[name]
    if n & (n - 1) == 0:
        print('DKV completion', name, n, flush=True)


def _tokens(value, original):
    if (type(value) is list and 8192 <= len(value) <= 262144
            and (prompt_dispatch.maximum(value) is not None or token_scan.valid_ids(value))):
        # Pydantic's list validator returns a private list. Keep the same
        # non-aliasing contract and the original request's complete length.
        _hit('validated')
        return value.copy()
    return original(value)


def _specialize(node, model):
    from pydantic_core import core_schema
    if node['type'] == 'model-fields':
        fields = node['fields']
        old = fields['prompt']
        schema = old['schema']
        if (old['type'] != 'model-field' or schema['type'] != 'default'
                or schema.get('default') is not None
                or schema['schema']['type'] != 'nullable'):
            return None
        union = schema['schema']['schema']
        expected = {'type': 'list', 'items_schema': {'type': 'int', 'ge': 0, 'metadata': {}}}
        if (set(union) != {'type', 'choices'} or union['type'] != 'union'
                or union['choices'][0] != expected):
            return None
        # Keep the default on the outside for missing or null prompts.
        entry = dict(old, schema=dict(schema, schema=core_schema.no_info_wrap_validator_function(
            _tokens, schema['schema'])))
        return dict(node, fields=dict(fields, prompt=entry))
    if node['type'] not in ('function-before','function-wrap','function-after','model'):
        return None
    if node['type'] == 'model' and node['cls'] is not model:
        return None
    child = _specialize(node['schema'], model)
    return dict(node, schema=child) if child is not None else None


def _validator(adapter, model):
    from pydantic_core import SchemaValidator
    sc = adapter.core_schema
    if (sc.get('type') != 'definitions' or len(sc['definitions']) != 1
            or sc['schema']['type'] != 'definition-ref'
            or sc['schema']['schema_ref'] != model.__pydantic_core_schema__['ref']
            or sc['definitions'][0] != model.__pydantic_core_schema__):
        return None
    modified = _specialize(sc['definitions'][0], model)
    return SchemaValidator(modified) if modified else None


def install_field():
    import fastapi
    import pydantic
    if (fastapi.__version__, pydantic.__version__) != ('0.136.3','2.14.4'):
        return
    from fastapi._compat.v2 import ModelField
    from pydantic_core import SchemaError, ValidationError
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    original = ModelField.validate
    if getattr(original, '_dkv_scan', False):
        return
    cached = (None, None)

    @wraps(original)
    def validate(field, value, *args, **kw):
        nonlocal cached
        if (active.get() and field.field_info.annotation is CompletionRequest
                and type(value) is dict and type(value.get('prompt')) is list
                and 8192 <= len(value['prompt']) <= 262144):
            adapter = field._type_adapter
            if adapter is not cached[0]:
                try:
                    cached = (adapter, _validator(adapter, CompletionRequest))
                except (KeyError, AttributeError, ValueError, IndexError, TypeError, SchemaError):
                    cached = (adapter, None)
            if cached[1] is not None:
                try:
                    return cached[1].validate_python(value, from_attributes=True), []
                except ValidationError:
                    # Let FastAPI add locations to the original validation errors.
                    pass
        return original(field, value, *args, **kw)
    validate._dkv_scan = True
    ModelField.validate = validate


def install_renderer():
    from vllm.renderers.base import BaseRenderer
    original = BaseRenderer.render_cmpl_async
    if getattr(original, '_dkv_direct', False):
        return

    @wraps(original)
    async def render(self, prompts, tok_params=None, *, prompt_extras=None,
                     skip_mm_cache=False):
        if (active.get() and type(prompts) is list and len(prompts) == 1
                and type(prompts[0]) is dict and set(prompts[0]) == {'prompt_token_ids'}
                and type(prompts[0]['prompt_token_ids']) is list
                and 8192 <= len(prompts[0]['prompt_token_ids']) <= 262144
                and tok_params is not None and not tok_params.needs_detokenization
                and not prompt_extras
                and type(self).render_prompts_async is BaseRenderer.render_prompts_async
                and type(self).tokenize_prompts_async is BaseRenderer.tokenize_prompts_async):
            # The 0.26 base methods use three one-task gathers. Use exactly
            # their item handlers in order, preserving await and cancellation.
            start = time.time()
            one = await self._render_prompt_async(prompts[0])
            tokens = await self.tokenize_prompt_async(one, tok_params)
            self._apply_prompt_extras([tokens], prompt_extras)
            result = await self.process_for_engine_async(
                tokens, start, skip_mm_cache=skip_mm_cache)
            _hit('direct')
            return [result]
        return await original(self, prompts, tok_params,
                              prompt_extras=prompt_extras, skip_mm_cache=skip_mm_cache)
    render._dkv_direct = True
    BaseRenderer.render_cmpl_async = render


def install_maximum():
    """Only change the max(list, default=0) reduction inside the ID validator.

    Keep the installed function body, including its length, modality,
    tokenizer and model vocabulary checks. Never patch builtins or the
    module namespace. Scan the current list, even if it was validated
    earlier, since rendering can mutate the prompt.
    """
    import types
    import vllm
    from vllm.v1.engine.input_processor import InputProcessor
    original = InputProcessor._validate_model_input
    if (vllm.__version__ != '0.26.0' or not isinstance(original, types.FunctionType)
            or original.__module__ != InputProcessor.__module__ or 'max' in original.__globals__
            or 'max' not in original.__code__.co_names or getattr(original,'_dkv_max',False)):
        return

    def maximum(value, *args, **kwargs):
        if (not args and kwargs == {'default':0} and type(value) is list
                and 8192 <= len(value) <= 262144 and active.get()
                and token_scan._module is not None):
            result = prompt_dispatch.maximum(value)
            if result is None:
                result = token_scan._module.max_id(value)
            if result is not None:
                _hit('maximum')
                return result
        return max(value, *args, **kwargs)

    scoped = types.FunctionType(original.__code__,dict(original.__globals__,max=maximum),
                                original.__name__,original.__defaults__,original.__closure__)
    scoped.__kwdefaults__ = original.__kwdefaults__
    scoped = wraps(original)(scoped)
    scoped._dkv_max = True
    InputProcessor._validate_model_input = scoped


def install():
    if token_scan.initialize() is not None and os.getenv('DKV_TYPED_PROMPT', '1') == '1':
        install_field()
        prompt_dispatch.install(active)
        if os.getenv("DKV_TOKEN_MAX", "1") == "1":
            install_maximum()
    if os.getenv('DKV_DIRECT_RENDER', '1') == '1':
        install_renderer()
