"""Private exact E2B complete-K6 cycle hook: resident publish replaces disk export."""
import ast
import hashlib
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / 'e2b-grpo-full-cycle-entry-v5.py'
SHA = '21f6670b3ce9093bb342723baedcbdb972545ac87d21007e77c07391e3126fcd'


def require(ok, message):
    if not ok: raise ValueError(message)


def expected_shapes(config):
    """Config-only exact native full A/B topology; no payload/model construction."""
    shapes = {}
    cutoff = config['num_hidden_layers'] - config['num_kv_shared_layers']
    for i, kind in enumerate(config['layer_types']):
        full = kind == 'full_attention'
        dim = config['global_head_dim'] if full else config['head_dim']
        kv = (config.get('num_global_key_value_heads') or config['num_key_value_heads']) if full else config['num_key_value_heads']
        targets = {'q_proj': config['num_attention_heads'] * dim}
        if i < cutoff and not (full and config['attention_k_eq_v']): targets['v_proj'] = kv * dim
        for target, out in targets.items():
            stem = f'base_model.model.model.language_model.layers.{i}.self_attn.{target}'
            shapes[stem+'.lora_A.weight'] = [32, config['hidden_size']]
            shapes[stem+'.lora_B.weight'] = [out, 32]
    require(len(shapes) in (100, 220), 'Original small/large full native adapter topology')
    return shapes


def bind_e2b_cycle(private_original, *, enabled=False):
    """Keep original K6 collection/validation and checks; change retained-state witness.

    learn_export becomes a caller-owned update+GPU-publication callback, and
    fresh_learner_reload becomes a retained-state audit callback. Its name is
    retained only to keep the original callback signature. It cannot return an
    old fresh_process=True witness. No admission/protocol is supplied here.
    """
    require(enabled is True and hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() == SHA,
            'Default-off exact original cycle source')
    require(isinstance(private_original.full_cycle, FunctionType), 'Actual private original cycle')
    # Preserve the supplied current protocol's group identity. The off-policy
    # facade renders constants privately; reading its physical file alone would
    # silently restore the older v5 document identity and fail its validator.
    def constants(value):
        if isinstance(value, tuple):
            for item in value: yield from constants(item)
        else: yield value
    atoms = list(constants(private_original.full_cycle.__code__.co_consts))
    groups = [x for x in atoms if isinstance(x, str) and 'fresh_K6_group' in x]
    require(len(groups) == 1, 'One actual current complete-K6 document identity')
    protocol = 'prospective_actual_q_clipped_token_surrogate_v1'
    has_protocol = 'optimization_protocol' in atoms
    require(not has_protocol or protocol in atoms, 'Known current explicit protocol')
    node = next(n for n in ast.parse(ORIGINAL.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'full_cycle')
    source = ast.get_source_segment(ORIGINAL.read_text(), node)
    seams = [
        ("learner['adam_restored'] is True", "learner['adam_preserved'] is True"),
        ("learner['rank_rng_restored'] is True", "learner['rank_rng_preserved'] is True"),
        ("learner['fresh_process'] is True", "learner['fresh_process'] is False and learner['retained_state_verified'] is True"),
        ("'e2b_grpo_full_cycle_v5'", "'e2b_resident_GPU_reload_complete_K6_cycle_v1'"),
        ("'scope':'Parent callback complete-cycle boundary includes freshK6/tools/grader/update/export/actorreload/freshlearnerreload; no32k/qualityclaim'",
         "'scope':'Complete freshK6/tools/grader/update/GPUexport/actorreload/retainedAdamRNGaudit; runtime and quality held'"),
        ("'fresh_learner_reload':learner", "'retained_learner_audit':learner"),
    ]
    if groups[0] != 'e2b_native_fresh_K6_group_v5':
        seams.append(("'e2b_native_fresh_K6_group_v5'", repr(groups[0])))
    if has_protocol:
        seams.extend([
            ("'actor_identity':identity,'rollouts':records,'direct_source_sha256':links}",
             "'actor_identity':identity,'rollouts':records,'direct_source_sha256':links,'optimization_protocol':"+repr(protocol)+"}"),
            ("'new_tool_attempts':6,", "'new_tool_attempts':6,'optimization_protocol':"+repr(protocol)+","),
        ])
    rewritten = source
    for before, after in seams:
        require(rewritten.count(before) == 1 and after not in rewritten, 'Exact original cycle seam')
        rewritten = rewritten.replace(before, after, 1)
    inverse = rewritten
    for before, after in reversed(seams): inverse = inverse.replace(after, before, 1)
    require(inverse == source, 'Whole cycle inverse apart from typed retained-state witness')
    namespace = dict(private_original.__dict__)
    exec(compile(rewritten, str(ORIGINAL)+':resident_GPU_reload', 'exec'), namespace)
    return namespace['full_cycle']


async def quiescent_reload(engine, actor_worker_method, reload_message, *, enabled=False):
    """Actual installed AsyncLLM API; actor worker method owns graph/slot epoch.

    Parent admission must close HTTP/tool submission before entering. Only a
    new complete-group cycle can call this. Exceptions deliberately leave the
    engine paused; there is no finally-resume after a partial slot mutation.
    """
    require(enabled is True, 'Quiescent reload default off')
    await engine.pause_generation(mode='wait', clear_cache=True)
    require(await engine.is_paused(), 'Actor scheduler paused after complete drain')
    result = await engine.collective_rpc(actor_worker_method, args=(reload_message,))
    require(result and all(row['slot_epoch_committed'] is True
                           and row['epoch'] == reload_message['epoch'] for row in result),
            'All actual actor ranks committed the same slot epoch')
    await engine.resume_generation()
    return result
