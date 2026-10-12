"""Fresh identity-bound source-map union; original build and model gates retained."""
import ast
import hashlib
import json
from pathlib import Path

_physical=Path(__file__).resolve()
_prior=_physical.with_name('grpo31-current-boot-startup-authority-resume-20261011-helper-v2.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='5adaf9cb2ea648cbd522aa3adda847f95f354acd5527775d4fc97c9139eb6573':
    raise ValueError('Frozen original source-map union/model build helper')
_tree=ast.parse(_raw)
_tree.body.pop()
exec(compile(_tree,str(_physical),'exec'),globals())
BINDINGS=HERE/'baseline32k-vllm-batch-current-bindings-v2.json'


def current_bindings():
    raw=BINDINGS.read_bytes()
    if not 0<len(raw)<=65536:
        raise ValueError('Bounded fresh identity/source bindings')
    row=json.loads(raw)
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if (row['schema']!='baseline32k_vllm_currentboot_bindings_v2' or row['boot_id']!=boot
            or row['source_proof_passed'] is not True or row['actor_authorized'] is not False):
        raise ValueError('Fresh current-boot source binding, separate actor authority required')
    for name in ('model_bridge','native_library','interpreter','diagnostic','current_preparation','current_review'):
        ref=row[name]
        value,actual=load(PRIOR,PRIOR_SHA).metadata(Path(ref['path']),ref['sha256'])
        if actual!=ref:
            raise ValueError('Exact fresh currentboot identity/source reference')
        if name in ('model_bridge','native_library','interpreter') and json.loads(value)['boot_id']!=boot:
            raise ValueError('Same boot for current identity observations')
    return row


def build_current_manifest(admission_spec):
    refs=current_bindings()
    prior = load(PRIOR, PRIOR_SHA)
    assembly = load(ASSEMBLY, ASSEMBLY_SHA)
    _, diagnostic_ref = prior.metadata(Path(refs['diagnostic']['path']),refs['diagnostic']['sha256'])
    raw, preparation_ref = prior.metadata(Path(refs['current_preparation']['path']),refs['current_preparation']['sha256'])
    preparation = json.loads(raw)
    plan, _ = assembly.admission(admission_spec)
    if plan['original_diagnostic_packet'] != diagnostic_ref or plan['root_current_boot_authority_preparation'] != preparation_ref:
        raise ValueError('Exact fresh diagnostic and currentboot source preparation')
    if preparation['schema'] != 'grpo31_current_boot_startup_authority_preparation_v2' or not preparation['source_proof_passed']:
        raise ValueError('Current authority source proof')
    if plan['root_model_identity_ref']!=refs['model_bridge'] or plan['root_current_boot_authority_review_ref']!=refs['current_review']:
        raise ValueError('Explicit same currentboot model/source review binding')
    manifest = assembly.build(admission_spec)
    result = current_source_union(manifest, preparation['source_sha256'])
    result['source_sha256'][str(Path(preparation_ref['path']).relative_to(ROOT))] = preparation_ref['sha256']
    result['source_sha256'][str(BINDINGS.relative_to(ROOT))]=hashlib.sha256(BINDINGS.read_bytes()).hexdigest()
    return result


if __name__=='__main__':
    print('DEFAULT_OFF_CURRENTBOOT_BINDING_ORIGINAL_MODEL_GATE')
