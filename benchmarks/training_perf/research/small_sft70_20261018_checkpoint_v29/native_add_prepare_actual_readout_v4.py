"""Once-only bounded CPU closure after the original actual-update receipt."""
from pathlib import Path
import hashlib,json,subprocess,datetime
R=Path('/home/kd/Desktop/proj/gemma_swe');O=R/'benchmarks/results/training_perf/small_sft70_20261016';Q=R/'benchmarks/results/training_perf/gpu_queue/jobs'
def sha(p):
 d=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(2**20):d.update(b)
 return d.hexdigest()
label='small-sft70-native-add-verify1-20261018-v4';receipt=json.loads((Q/label/'receipt.json').read_text());assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
folder=O/'native-add-verify1-v4'
files=[folder/'result.json']+[folder/f'rank{rank}.{suffix}' for rank in range(6) for suffix in ('json','runner-complete.json','allocator.json','int8-recipe.json','unbind-inputs.json','compressed-attention.json','int8-forward-cache.json','training-state.safetensors','native-add-pool.json')]+[O/n for n in ('pilot6_closed_v1.json','unbind-cli-help-v1/rank0.unbind-inputs.json','sparse-score-pilot6-v1/rank0.sparse-score.json','compressible-build-v1/result.json')]
files += [Path(json.loads((O/'native-add-primitive-ready-CPU-v1/result.json').read_text())['proof_root'])/'selective/selective.so',O/'compressed-pool-CPU-v1/build/compressed_pool.so']
manifest=O/'native_add_actual_inputs_v4.json'
data=dict(GPU_label=label,files={str(p):sha(p) for p in files},scope='Exact final actual-update inputs, SHA256 verified by entrypoint before tensor/JSON qualification. Raw193MB checkpoint data remains in original completed cohort; no duplicate model states added to CPU source archive.')
with manifest.open('x') as f:f.write(json.dumps(data,indent=2)+'\n')
paths=[R/'benchmarks/training_perf'/n for n in ('gpu_queue.py','small_sft_native_add_actual_readout_v4.py')]+[O/n for n in ('native_add_actual_close_v4.py','native_add_prepare_actual_readout_v4.py')]+[manifest]+[Q/label/n for n in ('job.json','launch.json','receipt.json')]
reason=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),decision='Closeexactcompleted1warm+1genuineAdamupdate. Verifyallfinaldatahashes before945FP32checks/10,366,540,800coords,all400finitebyteequalreplicas/all6,currentobjective/usefulFLOPs/LoRA/masks/cache/PLE/schedule/nativekernel/allocator. New8combinedcompressedstores/zeroerrors/live/23-30GiB/120MLPcalls/rankand40*(tokens +/-12288)rows mandatory. Originalcaps unchanged. Candidate-activewarmup945FP32checks plusoneactualmeasuredcallbackscope, bothzerocallbackerrors/nativeincludedprivatepool/zero4GiBbackendcleanup andbothwarm/measuredcombinedmemorycaps mandatory. Integrity+numericalqualification only, notperformance/quality/MFU.',bounds='CPU120s2CPU2math16GiB, CUDAhidden. Compactexactinputhashmanifest pinned/selfverifiedinentrypoint; originalstatesnotduplicatedintoCPUarchive. EveryGPUimmutablecodearchiveverifiedbycloser.')
job=dict(kind='cpu',gpus=[],label='small-sft70-native-add-actual-readout-CPU-20261018-v4',cpu_threads=2,worker_threads=2,max_ram_gib=16,timeout_seconds=120,command=[str(R/'benchmarks/.venv/bin/python'),str(R/'benchmarks/training_perf/small_sft_native_add_actual_readout_v4.py')],source_sha256={str(p):sha(p) for p in paths},decision=json.dumps(reason))
p=O/(job['label']+'.json')
with p.open('x') as f:f.write(json.dumps(job,indent=2)+'\n')
subprocess.run([str(R/'benchmarks/.venv/bin/python'),str(R/'benchmarks/training_perf/gpu_queue.py'),'enqueue',str(p)],check=True)
