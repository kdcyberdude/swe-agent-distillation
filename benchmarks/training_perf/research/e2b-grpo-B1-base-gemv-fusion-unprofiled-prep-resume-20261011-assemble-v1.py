"""Default-off root assembly for a separately admitted original unprofiled pair."""
import hashlib
from pathlib import Path
from types import ModuleType

_H = Path(__file__).resolve().parent
_BASE = _H / 'e2b-grpo-B1-base-gemv-fusion-actor-root-prep-resume-20261011-assemble-v1.py'
_BASE_SHA = '57a7e516b82694dc3ff1ebd23d4c47997e588c314e7f3e043dc1a20ff75e7acf'
_raw = _BASE.read_bytes()
if hashlib.sha256(_raw).hexdigest() != _BASE_SHA:
    raise ValueError('Exact frozen B1 diagnostic construction provider')
_provider = ModuleType('_original_B1_root_assembly_only')
_provider.__file__ = str(_BASE)
exec(compile(_raw, str(_BASE), 'exec'), vars(_provider))
_original = _provider._source
NUMERICAL = dict(path=str(_H / 'e2b-grpo-B1-base-gemv-fusion-actor-actual-readout-resume-20261011-prerequisite-v1.json'),
                 bytes=19042, sha256='783dc38831e27a23f9dd540527320bffc37bb3ba3785f4ccf06d6f0d26051be5')
UNPROFILED_SCOPE = 'Root may prepare only original unprofiled_pair after exact actual represented-operand prerequisite and fresh current authority; no launch authorized by this source review'
_changes = (
    ("PREFIX = 'e2b-grpo-B1-base-gemv-fusion-actor-root-resume-20261011-'",
     "PREFIX = 'e2b-grpo-B1-base-gemv-fusion-unprofiled-root-resume-20261011-'"),
    ('e2b_B1_base_epilogue_root_assembly_decision_v1', 'e2b_B1_unprofiled_root_assembly_decision_v1'),
    ('e2b_B1_base_epilogue_actual_root_assembly_cost_v1', 'e2b_B1_unprofiled_actual_root_assembly_cost_v1'),
    ('e2b_B1_base_epilogue_actual_root_assembly_result_v1', 'e2b_B1_unprofiled_actual_root_assembly_result_v1'),
    ('Original native/private B1 base+epilogue graph1 represented-operand diagnostic; observer overhead, actual operand qualification held; no actor gain, GRPO cycle or quality promotion',
     'Original native/private B1 base+epilogue graph1 unprofiled pair after reviewed actual represented operands; fresh timing diagnostic only, no actor gain, GRPO cycle or quality promotion'),
    ("    authority_ref = ref(OUTPUTS['authority'], authority)",
     "    authority.update(actual_operand_numerical_prerequisite=NUMERICAL, independent_unprofiled_assembly_review=input_refs['independent_assembly_review'])\n    authority_ref = ref(OUTPUTS['authority'], authority)"),
    ("    plan = copy.deepcopy(prep['root_plan_skeleton'])",
     "    plan = copy.deepcopy(prep['root_plan_skeleton'])\n    plan.update(fusion_phase='unprofiled_pair', fusion_numerical_prerequisite=NUMERICAL)"),
    ("    manifest = copy.deepcopy(prep['queue_proposal'])",
     "    manifest = copy.deepcopy(prep['queue_proposal'])\n    manifest['label']='e2b_grpo_B1_base_epilogue_unprofiled_graph1_actor_resume_20261011_gpu0_v1'"),
    ("    prep, review, identity = [reads.metadata(r) for r in (PREP, REVIEW, IDENTITY)]",
     """    require(decision['fusion_phase']=='unprofiled_pair' and decision['actual_operand_numerical_prerequisite']==NUMERICAL
        and decision['root_authorized_unprofiled_after_actual_numerical'] is True,
        'Separate root decision after exact actual numerical prerequisite')
    require(assembly_review['eligible_source_scope']==UNPROFILED_SCOPE and assembly_review['unprofiled_pair_eligible'] is True
        and assembly_review['actual_operand_numerical_prerequisite']==NUMERICAL,
        'New independent unprofiled assembly scope; original diagnostic review remains unchanged')
    numerical = reads.metadata(NUMERICAL)
    refs['actual_operand_numerical_prerequisite'] = NUMERICAL
    prep, review, identity = [reads.metadata(r) for r in (PREP, REVIEW, IDENTITY)]"""),
    ("        interpreter_realpath=str(Path(INTERPRETER).resolve()), interpreter_stat=same_stat(INTERPRETER), source_sha256=source)",
     "        interpreter_realpath=str(Path(INTERPRETER).resolve()), interpreter_stat=same_stat(INTERPRETER), source_sha256=source, numerical=numerical)"),
)
_source = _original
for _before, _after in _changes:
    if _source.count(_before) != 1:
        raise ValueError('One exact phase/provenance/owned-name seam')
    _source = _source.replace(_before, _after, 1)
_inverse = _source
for _before, _after in reversed(_changes):
    if _inverse.count(_after) != 1:
        raise ValueError('Unique inverse of unprofiled source seam')
    _inverse = _inverse.replace(_after, _before, 1)
if _inverse != _original:
    raise ValueError('Whole original source inverse: owner/model/lease/request/resources unchanged')
_guard = "if __name__ == '__main__': main()"
if _source.count(_guard) != 1:
    raise ValueError('One deferred default-off physical entry')
exec(compile(_source.replace(_guard, '', 1), __file__ + ':original_unprofiled_phase_inverse', 'exec'), globals())
_construct = construct


def construct(prep, review, identity, original, dispatch, interpreter_identity, context, input_refs):
    require(review['eligible_source_scope'] == 'Root may prepare only represented_operands diagnostic after fresh exact current authority; no actual launch authorized by this review'
            and review['unprofiled_pair_eligible'] is False, 'Original source review remains diagnostic-only')
    require(prep['root_plan_skeleton']['fusion_phase'] == 'represented_operands'
            and prep['root_plan_skeleton']['fusion_numerical_prerequisite'] is None,
            'Frozen PREP preserved; phase earned separately')
    numerical = context['numerical']
    require(input_refs['actual_operand_numerical_prerequisite'] == NUMERICAL
            and numerical['passed'] is True and numerical['binding_sha256'] == prep['source_sha256'][str(H/(ACTOR+'binding-v1.py'))]
            and numerical['original_identity'] == prep['original_contract']['identity']
            and numerical['actual_post_request_GPU_replay_operands'] is True
            and numerical['native_candidate_FP32_conditioning_passed'] is True
            and numerical['projection_count'] == 75 and numerical['GPU_replay_ordinal_delta'] == 336,
            'Exact reviewed actual actor represented operands before unprofiled construction')
    require(all(numerical[k] is False for k in ('comparable_gain','performance_qualified','quality_qualified','whole_cycle_qualified','genuine_learner','automatic_promotion')),
            'Actual numerical prerequisite does not promote performance/quality')
    products = _construct(prep, review, identity, original, dispatch, interpreter_identity, context, input_refs)
    require(products['plan']['fusion_phase'] == 'unprofiled_pair' and products['plan']['fusion_numerical_prerequisite'] == NUMERICAL
            and products['plan']['source_sha256'] == {**prep['source_sha256'], PREP['path']:PREP['sha256']}
            and len(products['plan']['source_sha256']) == 155, 'Only phase/ref change in original exact155 actor plan')
    manifest = products['manifest']
    require(manifest['gpus'] == [0] and manifest['cpu_threads'] == 3 and manifest['max_ram_gib'] == 50
            and manifest['timeout_seconds'] == 500 and manifest['worker_threads'] == 1
            and manifest['frozen_actor_math_threads'] == 2 and products['plan']['pair_external_seconds'] == 480
            and products['plan']['budget']['external_seconds'] == 240, 'Original child2/parent1 and240/480/500 resource scopes')
    return products


if __name__ == '__main__': main()
