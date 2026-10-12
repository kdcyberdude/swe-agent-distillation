"""Source/compact-evidence preparation only; no payload, framework or admission."""
import argparse
from pathlib import Path

worker=__import__('baseline32k-small-SFT-native-window-pilot-worker-v1')
controller=__import__('baseline32k-small-SFT-native-window-pilot-controller-v1')
HERE,ROOT=worker.HERE,worker.ROOT

def build():
    base=worker.read(HERE/'grpo-fullcycle-root-default-20261011-baseline32k-small-sft-PREP-profile-v6.json')
    directory=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-sft-backward-profile-v6/worker'
    control=worker.read(directory/'result.json');receipt=worker.read(directory.parent/'receipt.json')
    worker.require(receipt['exit_code']==0 and worker.read(directory/'summary.json')['passed'] is True
        and control['inputs_sha256']=='0c50d3602c63a73c8cca7c553625e6e307a3e71f2c24b6c14e5571e1b87d6fac'
        and control['source_sha256']==worker.sha(ROOT/'benchmarks/training_perf/sft.py')
        and control['model_config_sha256']==worker.sha(ROOT/'models/gemma-4-E2B-it/config.json'),
        'Earned original32K native reset/Adam1 source/input/config control')
    worker.require(len(control['per_rank'])==6 and all(len(row['rows'])==2 and row['rows'][1]['optimizer_step']==1
        and row['rows'][1]['input_tokens']==worker.OPERATION['actual_tokens'][rank]
        for rank,row in enumerate(control['per_rank'])),'All6 native first-step rows')
    sources=dict(base['source_sha256'])
    evidence=[directory.parent/'receipt.json',directory/'summary.json',directory/'result.json']
    for rank in range(6):
        metadata=worker.read(directory/f'rank{rank}.training-state.json')
        worker.require(len(metadata['parameter_names'])==100 and len(metadata['tensors'])==400
            and metadata['world_size']==6 and metadata['rank']==rank,'Original100 adapter/Adam state metadata')
        evidence.extend([directory/f'rank{rank}.training-state.json',directory/f'rank{rank}.json'])
    paths=[HERE/f'baseline32k-small-SFT-native-window-pilot-{name}-v1.py'
        for name in ('binding','worker','controller','PREP-build','CPUproof')]
    paths += [HERE/'baseline32k-small-SFT-native-window-pilot-CPUproof-v1.json',
        HERE/'baseline32k-small-sft-window-attention-operation-v1.py',
        HERE/'baseline32k-small-sft-window-attention-worker-v1.py',
        HERE/'baseline32k-SFT600-observer-v1.py',
        HERE/'baseline32k-large-SFT-fusedKV-pilot-controller-v1.py',
        HERE/'baseline32k-small-sft-window-attention-timing-PREP-v1.json']
    # The reused large metrics leaf imports its pinned default-off worker/old
    # controllers. Include their earned complete PREP closure, without reading
    # any native tensor/state/model payload in this preparation.
    extra=worker.read(HERE/'baseline32k-large-SFT-fusedKV-pilot-PREP-v1.json')['source_sha256']
    for name,digest in extra.items():
        worker.require(name not in sources or sources[name]==digest,'No conflicting inherited source pin')
        sources[name]=digest
    for path in paths+evidence:sources[str(path)]=worker.sha(path)
    baseline=dict(directory=str(directory),state_path=str(directory/'rank2.training-state.safetensors'),
        state_stat=controller.stat(directory/'rank2.training-state.safetensors'),
        gradient_path=str(directory/'rank2.gradients.safetensors'),gradient_stat=controller.stat(directory/'rank2.gradients.safetensors'),
        initial_adapter_sha256=[row['initial_adapter_sha256'] for row in control['per_rank']],
        native_raw_gradient_sha256=control['per_rank'][2]['rows'][1]['gradient_sha256'],
        payload_scope='Canonical rank2 replicated DDP Adam1 state and preclip reduced gradient. Tensor bytes are not read during PREP; root/native comparison must verify actual retained payload joins.',
        profiled_native_timing=True)
    cost=dict(base['cost'],queue_seconds=210,worker_seconds=180,controller_seconds=200,
        owned_output_max_bytes=2*2**30,capture_max_bytes=512*2**20,disk_headroom_bytes=8*2**30)
    return dict(base,schema='baseline32k_small_SFT_native_window_pilot_PREP_v1',
        job_label='baseline32k-small-SFT-native-window32K-pilot-v1',operation=worker.OPERATION,cost=cost,
        inputs_sha256=control['inputs_sha256'],baseline=baseline,comparison_policy=controller.POLICY,
        source_sha256=sources,qualification=dict(sustained=False,numerical=False,training_quality=False),
        dispatch_hold_reasons=['Root source/native207/currentmodel/all6lease review and fresh admission required. Historical8166 direct agreement and12.53x diagnostic timing justify one32K pilot; absolute attentionFP32 qualification remains held.'],
        decision='Does original32K local-window FW+VJP reduce full-model time with preserved100-adapter raw-gradient and firstAdam structure? Warmup layer33 captured once before reset; no model/FP32 rerun or600s qualification.',
        original_flags=dict(deterministic=False,TF32=False,BF16_reduced_precision=False,FP16_reduced_precision=False),
        capture=dict(rank=2,layer=33,repetition=0,no_GPU_clone_or_contiguous=True,
            estimated_payload_bytes=26*32212*256*2,mask_payload=False,scope='Actual candidate warmup operands only; full32K operation accuracy remains pending.'))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if args.prepare:worker.write(worker.PREP,build())
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"payload_reads":0}')
