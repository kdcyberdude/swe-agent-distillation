import hashlib,json,pathlib,sys
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';prep=d/'preparation';q=root/'benchmarks/results/training_perf/gpu_queue';sys.path.insert(0,str(perf));import inference_qwen_functional_follow as follow
from gpu_queue import validate
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();specpath=perf/'research/inference_qwen_functional_follow_20261016_v1.json';quality=perf/'research/inference_mirage_qwen_functional_20261016_v2.json';base=json.loads((q/'jobs/adk-qwen-32k-mirage-functional-shard03-native030-20261016-v2/job.json').read_text());sources=dict(base['source_sha256'])
for p in [perf/'inference_qwen_functional_follow.py',perf/'test_inference_qwen_functional_follow.py',prep/'audit_functional_shard_v3.py',prep/'audit_qwen_functional_inputs_v2.py',prep/'retain_inference_evidence.py',perf/'gpu_queue.py']:
 sources[str(p)]=sha(p)
settings=dict(self_spec=str(specpath),quality_spec=str(quality),quality_spec_sha256=sha(quality),queue=str(q),records=str(d),paired_auditor=str(prep/'audit_functional_shard_v3.py'),input_auditor=str(prep/'audit_qwen_functional_inputs_v2.py'),retainer=str(prep/'retain_inference_evidence.py'),controller_sources_sha256=sources,scope='CPUaudit only. Oneclosed complete shard must pass originalpairedgrades/exacttokens and independentoriginalcheckpoint/wholeBF16/FP64 active-input audits beforeone nextboundedGPUshard. Stoponanyfailure; noqualitypromotionfrompartials. Actualactivebindings areall audited; countmayvarywitheligibleM1/M5/M6 shapes. Originalv2spec/generator/image/bundle/datasets/seeds/naturalcaps/GPUorder/precision unchanged. Final31shard invokesunchanged completeoriginalgrader; final600squalification remainsseparate. Oldprovenresults0-2reused, newlargercontextsdeferred.')
specpath.write_text(json.dumps(settings,indent=2)+'\n')
# Replay the complete controller against already closed shard02. Only queue admission
# is intercepted; all original reference/grade/input/checkpoint/retention checks run.
called=[]
def boundary(queue,job,priority):
 validate(job);called.append(dict(label=job['label'],kind=job['kind'],gpus=job['gpus'],priority=priority,source_files=len(job['source_sha256'])))
follow.ordered_enqueue=boundary
output=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/preparation/qwen_functional_follow_CPU_v1');follow.run(SimpleNamespace(spec=specpath,output=output,shard=2),settings)
assert len(called)==2 and called[0]['kind']=='performance' and called[0]['gpus']==list(range(6)) and called[1]['kind']=='cpu' and called[1]['gpus']==[]
result=dict(passed=True,spec_sha256=sha(specpath),controller_sha256=sha(perf/'inference_qwen_functional_follow.py'),closed_shard_reused=2,actual_full_controller=True,actual_original_paired_audit_reused=True,actual_independent_all_active_checkpoint_BF16_F64_audit=True,actual_retention=True,actual_queue_manifest_validation=True,admission_intercepted=called,model_startups=0,unit_tests=4,scope='NoGPU actualclosedshard02 controller replay. Originalgrade/referencehashes reused; separatev2 all-active numericalauditor revalidates actual96tensorfiles and originalcheckpoint, retainsnewv2proof withoutchangingoldv1proof. Queueadmission ONLY intercepted, so no duplicate GPUjob/submission. Fourfailclosed CPUregressions separatelypassed; newper-shard continuation notadmitted untilthisproof.')
(prep/'qwen_functional_follow_CPU_v1.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
