"""Default-off 32K-cap learner binding; original selected scores and loss retained.

Capacity and attention-operation evidence do not qualify whole-policy numerics
or quality. The actor retains its separate original arithmetic identity.
"""
from contextlib import contextmanager, ExitStack
import importlib.util
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ARITHMETIC = 'BF16_body_compact_FP32_sharedKV_attention_chunked_MLP_FP32_selected_head_baseline32k_v1'


def load(path,name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create(torch,*,enabled=False):
    if not enabled:
        raise ValueError('Explicit 32K baseline learner source/resource admission required')
    import e2b_grpo_native_v5 as native
    import e2b_attention_candidate_v2_integration as attention
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    compact = load(HERE/'baseline32k-small-grpo-attention-v1.py','baseline_compact_FP32_attention')
    chunks = load(HERE/'baseline32k-small-sft-mlp-chunks-v1.py','baseline_resident_MLP_chunks')
    active = dict(stack=None,policy=None,calls=None)

    def make_policy(*args,**kwargs):
        if active['stack'] is None or active['policy'] is not None:
            raise ValueError('One fresh policy inside the original full learner arithmetic context')
        for owner,name in native.PRECISION_FLAGS:
            setattr(owner,name,False)
        policy = native.make_policy(*args,**kwargs)
        active['policy'] = policy
        stack = active['stack']
        stack.enter_context(compact.binding(policy,torch,attention,enabled=True))
        stack.enter_context(chunks.binding(torch,gemma,enabled=True))
        active['calls'] = stack.enter_context(native.arithmetic_context())
        return policy

    @contextmanager
    def arithmetic_context():
        if active['stack'] is not None:
            raise ValueError('Owned complete learner context cannot nest')
        records = []
        saved = [getattr(owner,name) for owner,name in native.PRECISION_FLAGS]
        with ExitStack() as stack:
            active['stack'] = stack
            try:
                yield records
            finally:
                records.extend(active['calls'] or [])
                # Drain bindings before restoring flags or releasing the policy.
                stack.close()
                active.update(stack=None,policy=None,calls=None)
                for (owner,name),value in zip(native.PRECISION_FLAGS,saved):
                    setattr(owner,name,value)

    return SimpleNamespace(ARITHMETIC=ARITHMETIC,ACTOR_ARITHMETIC=native.ARITHMETIC,
        make_policy=make_policy,objective=native.objective,score_selected_actions=native.score_selected_actions,
        segment_loss=native.segment_loss,require_arithmetic_context=native.require_arithmetic_context,
        arithmetic_context=arithmetic_context,numerical_qualified=False,quality_qualified=False)


if __name__=='__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"learner_update_admitted":false}')
