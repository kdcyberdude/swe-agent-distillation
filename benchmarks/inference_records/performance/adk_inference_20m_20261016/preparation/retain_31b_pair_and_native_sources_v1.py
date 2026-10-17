import hashlib,json,pathlib,shutil,subprocess,sys
sys.path.insert(0,'/tmp');from retain_inference_evidence import retain
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-32k-native-pair-screen-20261016-v1';run=pathlib.Path(json.loads((job/'worker/campaign_location.json').read_text())['directory']);assert json.loads((job/'receipt.json').read_text())['exit_code']==0
retain(job,d/'31b_native_pair_v1/queue');retain(run,d/'31b_native_pair_v1/run');c=json.loads((run/'server_config.json').read_text());relative=str(pathlib.Path(c['native_server_log_path']).relative_to('/kaggle/working'))
program='''import hashlib,inspect,json,pathlib
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.core.sched.scheduler import Scheduler
root=pathlib.Path('/out');files=[]
def save(name,raw,source):
 target=root/name
 if target.exists():assert target.read_bytes()==raw
 else:target.write_bytes(raw)
 files.append(dict(name=name,source=source,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
log=pathlib.Path('/source')/RELATIVE;save('31b_pair_native_server_v1.log',log.read_bytes(),str(log))
for name,obj in [('qwen_GDNAttentionMetadata_v1.py',GDNAttentionMetadata),('qwen_mamba_block_aligned_split_v1.py',Scheduler._mamba_block_aligned_split)]:
 path=pathlib.Path(inspect.getsourcefile(obj));raw=inspect.getsource(obj).encode();save(name,raw,dict(path=str(path),whole_source_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
save('native_installed_sources_pair_log_manifest_v1.json',(json.dumps(dict(image_id=IMAGE,files=files,scope='Exact terminal pair server log and installed native metadata/scheduler excerpts, CPU-only export from pinned serving image. Whole source file hashes included; no GPU execution.'),indent=2)+'\\n').encode(),'CPU export manifest')
print(json.dumps(dict(files=len(files))))
'''.replace('RELATIVE',repr(relative)).replace('IMAGE',repr(json.loads((job/'worker/provenance.json').read_text())['spec']['image_id']))
subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','4g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1','--mount',f'type=bind,source={run},target=/source,readonly','--mount',f'type=bind,source={d}/preparation,target=/out','gemma-swe-adk-perf:0.30.0-split-v1','-'],input=program,text=True,check=True)
for p in (pathlib.Path(__file__),pathlib.Path('/tmp/audit_31b_pair_screen_v1.py')):shutil.copyfile(p,d/'preparation'/p.name)
