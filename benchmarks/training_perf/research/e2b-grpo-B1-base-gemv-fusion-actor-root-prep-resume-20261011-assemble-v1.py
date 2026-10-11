"""Default-off B1 diagnostic assembly; frozen root construction retained."""
import hashlib
from pathlib import Path

_H=Path(__file__).resolve().parent
_BASE=_H/'e2b-grpo-private-expand-root-assembly-resume-20261011-assemble-v1.py'
_BASE_SHA='1ffdd61d9ddb188682ce235b3f508d4e50dec7fcf1a5425ac31e7486514a1685'
_raw=_BASE.read_bytes()
if hashlib.sha256(_raw).hexdigest()!=_BASE_SHA:raise ValueError('Exact reviewed original root assembly')
_original=_raw.decode()
_changes=(
    ("PREFIX = 'e2b-grpo-private-expand-root-assembly-resume-20261011-'", "PREFIX = 'e2b-grpo-B1-base-gemv-fusion-actor-root-resume-20261011-'"),
    ("ACTOR = 'e2b-grpo-private-expand-actor-resume-20261011-'", "ACTOR = 'e2b-grpo-B1-base-gemv-fusion-actor-prep-resume-20261011-'"),
    ("PREP = dict(path=str(H / (ACTOR + 'preparation-v1.json')), bytes=102582,\n    sha256='8df8ac647cee769695cd395d5dd5fb31bac0792e975d91d5af6b8dc2a487b4dc')", "PREP = dict(path=str(H / (ACTOR + 'preparation-v1.json')), bytes=122562,\n    sha256='5c3a71022d6c6015676e4ed3864a5a22fb1f39a08b0827f3ab3d11b91563f6fe')"),
    ("REVIEW = dict(path=str(H / 'e2b-grpo-private-expand-actor-independent-resume-20261011-review-v1.json'), bytes=30116,\n    sha256='1051f3cba7cdc0e594d06697d0760dc459a8253826139b922caee0560da02c8e')", "REVIEW = dict(path=str(H / 'e2b-grpo-B1-base-gemv-fusion-actor-independent-resume-20261011-review-v1.json'), bytes=33983,\n    sha256='ad797cd33b761cf0c8af62856fb097d8f777d5ba9e40e4abba8542df12cd7ffe')"),
    ("len(prep['source_sha256']) == 126", "len(prep['source_sha256']) == 154"),
    ('Exact published independent 126-source review','Exact published independent 154-source review'),
    ("len(plan['source_sha256']) == 127", "len(plan['source_sha256']) == 155"),
    ('Exact 127-source actor plan; no helper keys appended','Exact 155-source actor plan; no helper keys appended'),
    ('actor_source_count=127','actor_source_count=155'),
    ('e2b_private_expand_root_assembly_decision_v1','e2b_B1_base_epilogue_root_assembly_decision_v1'),
    ('e2b_private_expand_actual_root_assembly_cost_v1','e2b_B1_base_epilogue_actual_root_assembly_cost_v1'),
    ('e2b_private_expand_actual_root_assembly_result_v1','e2b_B1_base_epilogue_actual_root_assembly_result_v1'),
    ('Original native/private registered expand graph1 actor screen; complete constructor/profile/capture eligibility held; no GRPO cycle or quality promotion',
     'Original native/private B1 base+epilogue graph1 represented-operand diagnostic; observer overhead, actual operand qualification held; no actor gain, GRPO cycle or quality promotion'),
)
_source=_original
for _before,_after in _changes:
    if _source.count(_before)!=1:raise ValueError('Exactly one reviewed B1 assembly identity/count seam')
    _source=_source.replace(_before,_after,1)
_inverse=_source
for _before,_after in reversed(_changes):_inverse=_inverse.replace(_after,_before,1)
if _inverse!=_original:raise ValueError('Whole original identity/owner/lease/resources/cleanup assembly inverse')
_guard="if __name__ == '__main__': main()"
if _source.count(_guard)!=1:raise ValueError('One deferred original entry')
exec(compile(_source.replace(_guard,'',1),__file__+':original_assembly_inverse','exec'),globals())
_construct=construct

def construct(prep,review,identity,original,dispatch,interpreter_identity,context,input_refs):
    require(review['eligible_source_scope']=='Root may prepare only represented_operands diagnostic after fresh exact current authority; no actual launch authorized by this review'
        and review['unprofiled_pair_eligible'] is False,'Independent diagnostic-only source scope')
    require(prep['root_plan_skeleton']['fusion_phase']=='represented_operands'
        and prep['root_plan_skeleton']['fusion_numerical_prerequisite'] is None
        and prep['root_plan_skeleton']['fusion_operation_readout']==prep['fusion_operation_readout'],
        'Only the first represented-operand phase; no invented numerical prerequisite')
    products=_construct(prep,review,identity,original,dispatch,interpreter_identity,context,input_refs)
    require(products['plan']['fusion_phase']=='represented_operands'
        and products['plan']['fusion_numerical_prerequisite'] is None
        and products['plan']['fusion_operation_readout']==prep['fusion_operation_readout'],
        'Constructed diagnostic phase is exact')
    manifest=products['manifest']
    require(manifest['gpus']==[0] and manifest['cpu_threads']==3 and manifest['max_ram_gib']==50
        and manifest['timeout_seconds']==500,'Original GPU0/3CPU/50GiB/500s envelope retained')
    require(products['plan']['pair_external_seconds']==480
        and products['plan']['budget']['external_seconds']==240,'Original 480s pair / 240s arm envelope retained')
    return products

if __name__=='__main__':main()
