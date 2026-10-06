"""Root dispatch of one full32768 eager-C norm backward; default dry run."""
import argparse
import copy
import json
from pathlib import Path
import sys

R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path.insert(0,str(G/'orchestration'))
import launch_context32k13_parent_v1 as controls
p=controls.p
PACKET=G/'reports/qat_bf16_context32k_backward_v20_CPU_candidate.json'
PACKET_SHA='02625dfbee498d7717e4a8c496f1ec153ff230865cc8b6f2d8c218ffdba52ca7'
TEMPLATE=G/'reports/qat_bf16_context32k_backward_v20_root_template_v1.json'
TEMPLATE_SHA='17dca83720bfe38304166d11a91becd08aa74fec7bd270354e569acdbae992ab'
REVIEW=G/'reports/qat_actor_eager_native_norm_forward_v1_independent_CPU_source_review24_v1.json'
REVIEW_SHA='d8d4fbc29ea0486f8a8753033b74f725f5562dd2f41c5c16064ced81aa20531a'
COMPONENT=G/'reports/actual_C_native_norm32768_component_verified_v1.json'
COMPONENT_SHA='496de7b8d2e4d8831dff9a6f3a3c991832e6d376478b11beabaad2bff504b492'


def build():
    candidate=controls.checked(PACKET,PACKET_SHA);t=controls.checked(TEMPLATE,TEMPLATE_SHA)
    controls.checked(REVIEW,REVIEW_SHA);proof=controls.checked(COMPONENT,COMPONENT_SHA)
    controls.require(candidate['CPU_guards_passed']==4 and candidate['CUDA_initialized'] is False,'BW20 CPU gates differ')
    controls.require(proof['actual_CUDA'] is True and proof['all3ranks_passed'] is True
        and proof['fullmodel32768_backward_qualified'] is False and proof['optimizer_steps']==0,'Actual bounded native norm component proof differs')
    m=copy.deepcopy(t['manifest_template']);m['unit']='grpo-lab-bf16context32kbackward20.service'
    controls.require(m['factory']=='qat_bf16_recomputed_policy_v25' and m['prompt_tokens']==m['action_tokens']==16384
        and m['resource_request']['ports']==[29766] and m['resource_request']['cpu_threads']==32
        and m['resource_request']['host_ram_peak_gib_estimate']+m['resource_request']['host_ram_reserve_gib']==200,
        'Exact all6 factory25 full32768 resource/runtime scope differs')
    controls.verify_pins(m['source_sha256'])
    for path in (PACKET,TEMPLATE,REVIEW,COMPONENT,Path(__file__)):
        m['source_sha256'][str(path.relative_to(R))]=p.sha(path)
    return t,m


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');parser.add_argument('--packet-sha');args=parser.parse_args()
    controls.require(not args.execute or args.packet_sha==PACKET_SHA,'Root execution requires concrete frozen BW20 packet SHA')
    t,m=build()
    if not args.execute:
        print(json.dumps({'CPU_dry_run_only':True,'id':m['id'],'source_count':len(m['source_sha256']),
            'combined_tokens':32768,'prompt_tokens':16384,'action_tokens':16384,'physical_gpu_indices':list(range(6)),
            'optimizer_steps':0,'port':29766}));return
    O=Path(m['resource_request']['artifact_root']);resources=controls.live_preflight(m,O)
    O.mkdir(mode=0o700);p.create(O/'manifest.json',m);mh=p.sha(O/'manifest.json')
    focused=copy.deepcopy(t['parent_focused_verification_v1_template'])
    focused.update(manifest_sha256=mh,source_sha256=m['source_sha256'],root_authorized_focused_delta=True)
    p.create(O/'parent_focused_verification_v1.json',focused)
    admission=copy.deepcopy(t['parent_admission_v1_template'])
    admission.update(root_authorized_once=True,manifest_sha256=mh,
        focused_verification_sha256=p.sha(O/'parent_focused_verification_v1.json'),**resources)
    p.create(O/'parent_admission_v1.json',admission)
    def bind(owner):
        gate=copy.deepcopy(t['parent_custom_backward_review_admission_v1_template'])
        gate.update(invocation_id=owner['invocation_id'],manifest_sha256=mh,
            source_sha256=m['source_sha256'],original_owner=owner)
        p.create(O/'parent_custom_backward_review_admission_v1.json',gate)
    owner=controls.launch_owned(m,O,bind)
    print(json.dumps({'launched_once':True,'unit':owner['unit'],'main_pid':owner['main_pid'],
        'invocation_id':owner['invocation_id'],'physical_gpu_indices':list(range(6)),
        'combined_tokens':32768,'optimizer_steps':0}),flush=True)


if __name__=='__main__':main()
