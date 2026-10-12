"""Compact earned task47 leaves/carry closure; root owns cycle/admission routes."""
import json
from pathlib import Path

binder=__import__('baseline32k-small-grpo-task47-binder-v1')
carry=__import__('baseline32k-small-grpo-task47-carry-state-v1')
HERE=binder.HERE

def build():
    native,state=binder.module(),carry.module();binder.source();carry.source();binder.control_semantics()
    prior=carry.prior_binding()
    paths=[Path(__file__).resolve(),Path(binder.__file__).resolve(),Path(carry.__file__).resolve(),binder.TEMPLATE,carry.TEMPLATE,
        HERE/'baseline32k-small-grpo-task47-selection-v1.json',HERE/'baseline32k-small-grpo-task47-binding-review-v1.py',
        HERE/'baseline32k-small-grpo-task47-binding-review-v1.json',binder.CONTROL_PROOF,
        HERE/'baseline32k-small-grpo-task47-controls-v1.py',HERE/'baseline32k-small-grpo-task47-controls-v2.py',
        HERE/'baseline32k-small-grpo-task47-continuation-readiness-PREP-v2.json',
        HERE/'baseline32k-small-grpo-task40-carry-state-v1.py',HERE/'baseline32k-small-grpo-task43-carry-state-v1.py',
        native.SOURCE,native.UPSTREAM,native.SELECTION,native.RESET,native.CONTROL,native.ENTRY,native.CLASSIFIER,native.EPISODE,native.IMAGE]
    sources={str(path):native.sha(path) for path in paths}
    review=json.loads((HERE/'baseline32k-small-grpo-task47-binding-review-v1.json').read_text())
    native.require(review['source_review_passed'] and review['exact_consumed_task_numbers']==[31,40,43,46]
        and review['actual_native_learner_carry_insertions']==1
        and review['actual_worker_body_executed'] is False,'Actual original public collector/learner source proof')
    sources.update(review['reviewed_source_sha256'])
    sources.update({value['path']:value['sha256'] for value in prior['refs'].values()})
    sources[prior['resume']['path']]=prior['resume']['sha256']
    sources.update(json.loads(native.SELECTION.read_text())['sources'])
    return dict(schema='baseline32k_small_GRPO_task47_binding_PREP_v1',default_off=True,dispatch_allowed=False,
        task_number=47,instance_id='requests_7328',source_sha256=sources,prior_zero_skip=prior,
        snapshot_sha256=native.SNAPSHOT,original_budget=dict(seeds=list(range(731731,731737)),K=6,
            combined_context_cap=32768,requests=8,generation_tokens=512,tool_seconds=30,
            external_collector_seconds=360,original_diagnostic_seconds=120,parent_seconds=3300,update_seconds=900,restore_seconds=180),
        qualification=dict(numerical=False,pilot_training_quality=False,broader_quality=False),
        actual_actor_rows=0,prior_groups_or_actor_rows_repeated=False,
        controls_scope='Original reference pytest0 and empty pytest1, no exclusions, exact published reset and cached originalimage; one CPU44 functional readiness, not a training-performance cohort.',
        payload_hashing_or_model_framework_GPU_Docker_calls=0,
        root_requirements=['Fresh entry/phase/learner/launch routes compose task47.create_entry and carry.bind once; native singleton before original factory; deadline-v2 unchanged.',
            'Baseline binding has exact prior_zero_skip but no resume_epoch; task47 K6 rows all new and identity/task snapshot rebound only by original live actor admission.',
            'Union complete inherited closure with these additional leaves, earned controls and exact prior-state refs. Original root current-content/owner/all6lease admission within60s before immediate enqueue.',
            'Retain actual all-zero skip when earned. Genuine learner update and complete-cycle evidence required for GRPO qualification; no manufactured reward/update/sustainedMFU.'])

if __name__=='__main__':
    path=HERE/'baseline32k-small-grpo-task47-binding-PREP-v1.json'
    with path.open('x') as stream:json.dump(build(),stream,indent=2,allow_nan=False);stream.write('\n')
