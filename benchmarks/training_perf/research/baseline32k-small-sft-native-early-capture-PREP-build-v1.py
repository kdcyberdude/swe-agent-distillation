"""Metadata/source-only held capture packet; no model/fixture/input-token reads."""
import argparse
from pathlib import Path
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v1')
HERE,ROOT=worker.HERE,worker.ROOT

def build():
    base_path=HERE/'grpo-fullcycle-root-default-20261011-baseline32k-small-sft-PREP-profile-v6.json'
    base=worker.read(base_path)
    directory=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-sft-backward-profile-v6/worker'
    control=worker.read(directory/'result.json');receipt=worker.read(directory.parent/'receipt.json')
    worker.require(receipt['exit_code']==0 and worker.read(directory/'summary.json')['passed']
        and control['source_sha256']==worker.sha(ROOT/'benchmarks/training_perf/sft.py')
        and control['model_config_sha256']==worker.sha(ROOT/'models/gemma-4-E2B-it/config.json'),
        'Earned unchanged native source/config/initial adapters')
    candidate_path=HERE/'baseline32k-small-sft-window32k-diagnostic-PREP-v2.json'
    candidate=worker.read(candidate_path)['fixture_metadata']
    digests=[row['initial_adapter_sha256'] for row in control['per_rank']]
    worker.require(len(digests)==6 and candidate['actual_initial_adapter_sha256']==digests[2]
        and candidate['source_repetition']==0 and candidate['rank']==2 and candidate['layer']==33
        and candidate['inputs_sha256']==control['inputs_sha256']
        and [row['rows'][0]['input_tokens'] for row in control['per_rank']]==worker.OPERATION['actual_tokens'],
        'Same original batch/rank2/repetition0 initial checkpoint as retained candidate33')
    proof_path=HERE/(worker.PREFIX+'CPUproof-v1.json');proof=worker.read(proof_path)
    worker.require(proof['passed'] and proof['framework_imports']==proof['GPU_calls']==proof['authority_calls']==0,
        'Actual CPU source/interface proof, no runtime qualification')
    sources=dict(base['source_sha256'])
    evidence=[base_path,directory/'result.json',directory/'summary.json',directory.parent/'receipt.json',
        candidate_path,proof_path,HERE/'baseline32k-small-sft-window-first-divergence-plan-v1.json']
    paths=[HERE/(worker.PREFIX+name+'-v1.py') for name in ('binding','worker','controller','PREP-build','CPUproof')]
    paths += [Path(worker.old.__file__),HERE/'grpo-fullcycle-root-default-20261011-baseline32k-small-sft-controller-profile-v6.py',
        HERE/'grpo-fullcycle-root-default-20261011-full60-worker-v7.py',HERE/'baseline32k-SFT600-observer-v1.py',
        HERE/'baseline32k-small-sft-mlp-chunks-v1.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/masking_utils.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/integrations/sdpa_attention.py']
    for path in paths+evidence:
        worker.require(path.stat().st_size<2**20,'Only bounded source/compact metadata is read')
        digest=worker.sha(path)
        worker.require(str(path) not in sources or sources[str(path)]==digest,'No changed inherited source')
        sources[str(path)]=digest
    for path,digest in proof['source_sha256'].items():worker.require(worker.sha(path)==digest,'Fresh frozen proof source')
    cost=dict(base['cost'],worker_seconds=100,controller_seconds=110,queue_seconds=120,cpu_threads=26,
        fixture_max_bytes=512*2**20,mask_max_bytes=2**20,anchors_max_bytes=256*2**10,
        owned_output_max_bytes=544*2**20,disk_headroom_bytes=8*2**30)
    return dict(base,schema='baseline32k_small_SFT_native_early_capture_PREP_v1',
        job_label='baseline32k-small-SFT-native-early-capture-v1',operation=worker.OPERATION,
        cost=cost,source_sha256=sources,inputs_sha256=control['inputs_sha256'],
        baseline=dict(initial_adapter_sha256=digests,native_closed_control=str(directory/'result.json'),
            source_model_config_sha256=control['model_config_sha256']),retained_candidate33=candidate,
        decision='Witness actual native mask/call and primal at layer1 before conditional VJP; compare native33 sampled anchors to already earned candidate33. No first-local-divergence assertion.',
        why_cheaper_data_insufficient='Existing candidate33 has no actual passed mask and only47 active dQ rows. Native baseline retains reduced gradients/state/trace, not early-layer QKVY/incoming. One native FW/BW sweep supplies actual incoming without another candidate pilot, warmup Adam, reset or repeated paid primitive test.',
        capture=dict(rank=2,layer=1,anchor_layer=33,repetition=0,
            expected_operand_tensor_bytes=428806144,extra_GPU_clone_bytes=0,
            CPU_copy_precedes_CPU_contiguous=True,mask_max_rows=32,
            FP32_mask_max_rows=8,mask_rows_header_reserve_bytes=4096,
            actual_mask_full_equivalence='UNKNOWN',first_local_mismatch='UNKNOWN',
            callbacks_fail_open=True,archive_only_after_all6_preclip_barrier=True),
        original_flags=dict(deterministic=False,TF32=False,BF16_reduced_precision=False,FP16_reduced_precision=False),
        qualification=dict(numerical=False,training_quality=False,performance=False,useful_MFU=None),
        dispatch_hold_reasons=['Root native-installed endpoints/current source/model/stat/headroom/owner/7-lease review and fresh admission required. PREP is not authority.',
            'Only future closed all6 native frontier/cleanup plus actual archives can earn fixture provenance. No candidate/mask/whole-training qualification from capture.'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:worker.write(worker.PREP,build())
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"payload_reads":0}')
