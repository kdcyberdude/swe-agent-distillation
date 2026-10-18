"""Guarded fresh matched six-update pilots after actual-gradient qualification."""
import argparse,datetime,hashlib,json,subprocess
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');O=R/'benchmarks/results/training_perf/small_sft70_20261016';Q=R/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=('control_before','candidate','control_after'),required=True);args=parser.parse_args()
actual=read(O/'native_add_actual_closed_v4.json');assert actual['passed']
assert len(actual['native_add_pool_details'])==6 and all(x['candidate_active_warmup'] and len(x['counters'])==2 for x in actual['native_add_pool_details'])
label='small-sft70-native-add-actual-readout-CPU-20261018-v4';receipt=read(Q/label/'receipt.json');assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
proofs=[O/'native_add_actual_closed_v4.json',O/'native_add_prepare_pilot_v1.py']+[Q/label/n for n in ('job.json','launch.json','receipt.json')]
if args.phase=='candidate':
 proof=O/'native_add_control_closed_v1.json';assert read(proof)['passed'];proofs.append(proof)
if args.phase=='control_after':
 proof=O/'native_add_pair_closed_v1.json';assert read(proof)['passed'] and read(proof)['cost_gate_vs_before_passed'];proofs.append(proof)
job=read(Q/'small-sft70-native-add-verify1-20261018-v4/job.json');assert all(sha(Path(p))==h for p,h in job['source_sha256'].items())
command=job['command'];command.remove('--verify-cache');command[command.index('--repeats')+1]='6'
worker=R/'benchmarks/training_perf/small_sft_native_add_model_run.py';assert command.count(str(worker))==1
if args.phase!='candidate':
 command[command.index(str(worker))]=str(R/'benchmarks/training_perf/small_sft_compressed_mlp_scratch_model_run.py')
 for flag in ('--compressed-pool-library','--native-add-pool-library'):
  index=command.index(flag);del command[index:index+2]
phase_names=dict(control_before=('control6-v1','control6'),candidate=('candidate6-v1','candidate6'),control_after=('after6-v1','after6'))
folder,suffix=phase_names[args.phase];folder='native-add-'+folder
command[command.index('--output')+1]='/alex/gemma_swe_artifacts/small_sft70_20261016/'+folder
job['label']='small-sft70-native-add-'+suffix+'-20261018-v1'
job['source_sha256'].update({str(p):sha(p) for p in proofs})
job['decision']=json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),decision='Freshmatchedsixgenuinecontinuousupdates after945actualFP32dXchecks/10,366,540,800coords,400finitebyteequalreplicastates/all6 andoriginalcache/attention/nativeDDP/PLE/schedule/usefulledger/memoryPASS. Phase='+args.phase+'. ControlcurrentbestR12288/selective/narrowINT8widezero/8compressedstores;candidateonlynativeout-addallocationpoolwithprimitivefilter, activeinstandardwarmupandall6measuredbackwards. Fixedmodel/quantprovenance/globalmaskedbatch/LoRA32qv/AdamW1e-5clip1/nativeFWD/3fulldenseMLPVJP unchanged.',bounds='240s24CPU4math128GiB/allGPU0-5exclusive/no6,originalcombined30GiB0/1/5 and23GiB2/3/4/32000-24576MiBboards/1GiBoutput. Eachpilotonewarmreset+6genuineupdates, verificationdisabled so timingnondiagnostic. Retaincoldsetup/cleanup/wholejob andall6samples/states, no resubmissionfromobservationtimeout.',gate='Controlmustpassall6rank400state/cache/cleanup/caps/usefulledger beforecandidateadmission. Candidatefull-update meanANDmedian mustimprove>1percent vsfreshbeforecontrol beforeaftercontrol. Thenrequiregainagainstbothcontrols beyonddrift onboth metrics before2seed17quality or sustained600/commonwindowDRAMPCIeenergy/wholejobtimequality. ShortpilotMFUprovisional; goal70notachievedbycomponentor6updates.'))
p=O/(job['label']+'.json')
with p.open('x') as f:f.write(json.dumps(job,indent=2)+'\n')
subprocess.run([str(R/'benchmarks/.venv/bin/python'),str(R/'benchmarks/training_perf/gpu_queue.py'),'enqueue',str(p)],check=True)
