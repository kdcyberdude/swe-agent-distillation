"""Root dispatch of one actual32768 native/literalnorm full-model backward."""
import copy
import json
from pathlib import Path
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import launch_context32k13_parent_v1 as controls

p = controls.p


def main():
    packet = G / 'reports/qat_bf16_context32k_backward_v19_CPU_candidate.json'
    template = G / 'reports/qat_bf16_context32k_backward_v19_root_template_v1.json'
    review = G / 'reports/qat_actor_literal_norm_forward_v1_independent_CPU_source_review_v1.json'
    candidate = controls.checked(packet, 'ab5f180e327f0f13fac4aad4f04ed885e74985ef8cca242a6ec9965bf3a1eb58')
    t = controls.checked(template, '4f6eae4600a394fb397ccacdd84d70b8ab26ca3a8f500ef87afadee214cdfc85')
    controls.checked(review, '61ba09267fc1ef92f769cba88bb4d24408976555fc14f6f18bf8953831a13e68')
    assert candidate['CPU_guards_passed'] == 4 and candidate['CUDA_initialized'] is False
    m = copy.deepcopy(t['manifest_template'])
    m['unit'] = 'grpo-lab-bf16context32kbackward19.service'
    assert m['factory'] == 'qat_bf16_recomputed_policy_v23'
    assert m['prompt_tokens'] == m['action_tokens'] == 16384
    controls.verify_pins(m['source_sha256'])
    for path in (packet, template, review, Path(__file__)):
        m['source_sha256'][str(path.relative_to(R))] = p.sha(path)
    O = Path(m['resource_request']['artifact_root'])
    resources = controls.live_preflight(m, O)
    O.mkdir(mode=0o700)
    p.create(O / 'manifest.json', m)
    mh = p.sha(O / 'manifest.json')
    focused = copy.deepcopy(t['parent_focused_verification_v1_template'])
    focused.update(manifest_sha256=mh, source_sha256=m['source_sha256'], root_authorized_focused_delta=True)
    p.create(O / 'parent_focused_verification_v1.json', focused)
    admission = copy.deepcopy(t['parent_admission_v1_template'])
    admission.update(root_authorized_once=True, manifest_sha256=mh,
        focused_verification_sha256=p.sha(O / 'parent_focused_verification_v1.json'), **resources)
    p.create(O / 'parent_admission_v1.json', admission)
    def bind(owner):
        gate = copy.deepcopy(t['parent_custom_backward_review_admission_v1_template'])
        gate.update(invocation_id=owner['invocation_id'], manifest_sha256=mh,
            source_sha256=m['source_sha256'], original_owner=owner)
        p.create(O / 'parent_custom_backward_review_admission_v1.json', gate)
    owner = controls.launch_owned(m, O, bind)
    print(json.dumps({'launched_once': True, 'unit': owner['unit'], 'main_pid': owner['main_pid'],
        'invocation_id': owner['invocation_id'], 'physical_gpu_indices': list(range(6)),
        'combined_tokens': 32768, 'optimizer_steps': 0}), flush=True)


if __name__ == '__main__':
    main()
