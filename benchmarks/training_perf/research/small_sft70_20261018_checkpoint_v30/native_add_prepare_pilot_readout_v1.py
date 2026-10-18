"""Once-only exact-input CPU cost closures; no duplicate checkpoint archives."""
import argparse,datetime,hashlib,json,subprocess
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');O=R/'benchmarks/results/training_perf/small_sft70_20261016';Q=R/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(2**20):h.update(b)
 return h.hexdigest()
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=('control','pair','bracket'),required=True);args=parser.parse_args()
phases=dict(control=[('control6','control6-v1')],pair=[('control6','control6-v1'),('candidate6','candidate6-v1')],bracket=[('control6','control6-v1'),('candidate6','candidate6-v1'),('after6','after6-v1')])
inputs=[];pins={}
for suffix,folder in phases[args.phase]:
 label='small-sft70-native-add-'+suffix+'-20261018-v1';receipt=read(Q/label/'receipt.json');assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
 job=read(Q/label/'job.json');assert all(sha(Path(p))==h for p,h in job['source_sha256'].items());pins.update(job['source_sha256'])
 directory=O/('native-add-'+folder)
 inputs += [directory/'result.json']+[directory/f'rank{rank}.{suffix}' for rank in range(6) for suffix in ('json','runner-complete.json','allocator.json','int8-recipe.json','int8-forward-cache.json','unbind-inputs.json','compressed-attention.json','training-state.safetensors')]
 if 'candidate6' in label:inputs += [directory/f'rank{rank}.native-add-pool.json' for rank in range(6)]
 inputs += [Q/label/n for n in ('job.json','launch.json','receipt.json')]
inputs += [O/n for n in ('native_add_actual_closed_v4.json','compressible-build-v1/result.json','unbind-cli-help-v1/rank0.unbind-inputs.json')]
manifest=O/f'native_add_{args.phase}_inputs_v1.json'
with manifest.open('x') as f:f.write(json.dumps(dict(phase=args.phase,files={str(p):sha(p) for p in inputs},scope='FinalSHA256inputs verifiedinentrypoint; modelstatesremainonlyinoriginalcohortswithoutCPUarchiveduplicates.'),indent=2)+'\n')
paths=[R/'benchmarks/training_perf'/n for n in ('gpu_queue.py','small_sft_native_add_pilot_readout.py','small_sft_sparse_score.py')]+[O/f'native_add_{args.phase}_close_v1.py',O/'native_add_prepare_pilot_readout_v1.py',manifest]
pins.update({str(p):sha(p) for p in paths})
reason=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),decision='Closefreshsixgenuineupdate '+args.phase+' withall400finitebyteequalreplicas/all6/currentR12288/chunks/cache/nativeattention/PLE/schedule/usefulledger/source/memory/cleanupgates. Bothcontrolandcandidate8stores/420MLPcalls/140*(tokens +/-12288)rows; candidateadditionally7nativepoolcalls/warm+6measured/error0/final0/eachphase combined23-30GiB; no privatememorydoublecount. RawfinalweightsSHAverifiedfromcompactmanifest, no duplicate modelweightsinCPUarchive. PairmeanANDmedian>1percentbeforeaftercontrol; bracketgainagainstbothcontrolsbeyonddriftbeforequality. Nocrosscohortbyteequalityassumption/noMFUmilestoneclaim.',bounds='CPU120s2CPU2math16GiB,CUDAnotvisible. All6samplesandfullmeasuredloopretained. ImmutableGPUcodearchivesandcurrentreadoutimports pinned. Datahashes verifiedbeforestate/JSONread.')
job=dict(kind='cpu',gpus=[],label='small-sft70-native-add-'+args.phase+'-readout-CPU-20261018-v1',cpu_threads=2,worker_threads=2,max_ram_gib=16,timeout_seconds=120,command=[str(R/'benchmarks/.venv/bin/python'),str(R/'benchmarks/training_perf/small_sft_native_add_pilot_readout.py'),'--phase',args.phase],source_sha256=pins,decision=json.dumps(reason))
p=O/(job['label']+'.json')
with p.open('x') as f:f.write(json.dumps(job,indent=2)+'\n')
subprocess.run([str(R/'benchmarks/.venv/bin/python'),str(R/'benchmarks/training_perf/gpu_queue.py'),'enqueue',str(p)],check=True)
