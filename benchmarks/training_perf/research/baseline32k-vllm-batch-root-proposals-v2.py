"""Default-off proposals bound to genuine new-boot identities; no admissions."""
import ast
import hashlib
import json
from pathlib import Path

_physical=Path(__file__).resolve()
_prior=_physical.with_name('grpo31-vllm-megakernel-resume-20261011-scheduler-root-proposals-v1.py')
_raw=_prior.read_bytes()
_expected='7294c2a0771e1028747259fe7090e6083edcf2802271a93089c5d532717e5e7e'
if hashlib.sha256(_raw).hexdigest()!=_expected:
    raise ValueError('Frozen original currentboot proposal gates')
_original=_raw.decode()
_pairs=(("P='grpo31-vllm-megakernel-resume-20261011-scheduler-'","P='baseline32k-vllm-batch-'"),
    ("P+'preparation-v1.json'","P+'preparation-v2.json'"),
    ("P+'parent-preparation-v1.json'","P+'parent-preparation-v2.json'"),
    ("P+'dispatch-preparation-v1.json'","P+'dispatch-preparation-v2.json'"),
    ("get('timeout_seconds')==140","get('timeout_seconds')==240"),
    ('timeout_seconds=240,added_GPU0_VRAM_cap_MiB=30000','timeout_seconds=340,added_GPU0_VRAM_cap_MiB=30000'))
_compiled=_original
for _before,_after in _pairs:
    if _compiled.count(_before)!=1:
        raise ValueError('One exact original proposal route/resource seam')
    _compiled=_compiled.replace(_before,_after)
_inverse=_compiled
for _before,_after in reversed(_pairs):
    _inverse=_inverse.replace(_after,_before)
if _inverse!=_original:
    raise ValueError('Entire original proposal inverse, boot/model/stat gates unchanged')
_tree=ast.parse(_compiled)
_tree.body.pop()
exec(compile(_tree,str(_physical),'exec'),globals())
_native_propose=propose


def propose(inputs):
    global CONTROL_REFS
    path=H/'baseline32k-vllm-batch-current-bindings-v2.json'
    raw,binding_ref=read(path)
    bindings=json.loads(raw)
    require(bindings['schema']=='baseline32k_vllm_currentboot_bindings_v2'
        and bindings['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and bindings['source_proof_passed'] is True and bindings['actor_authorized'] is False,
        'Exact fresh identity binding, no actor authorization')
    templates=checked(bindings['control_templates'])
    require(templates['schema']=='baseline32k_vllm_fresh_identity_CONTROL_TEMPLATES_v2'
        and templates['actor_authorized'] is False,'Fresh identity templates, not old permits')
    CONTROL_REFS=dict(CONTROL_REFS)
    CONTROL_REFS.update(templates['refs'])
    result=_native_propose(inputs)
    result['current_identity_bindings']=binding_ref
    result['old_closed_measurement_boot']='16a0d926-5510-458c-b152-0d03b3cbc079'
    return result


if __name__=='__main__':
    main()
