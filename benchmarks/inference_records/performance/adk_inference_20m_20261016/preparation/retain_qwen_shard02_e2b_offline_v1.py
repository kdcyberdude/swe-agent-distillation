import hashlib,json,pathlib,shutil,sys
sys.path.insert(0,'/tmp');from retain_inference_evidence import retain
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';q=root/'benchmarks/results/training_perf/gpu_queue/jobs'
for label,folder in [('adk-qwen-32k-mirage-functional-shard02-native030-20261016-v2','qwen_functional_shard02_v2'),('adk-e2b-32k-offline-companion-control-native030-20261016-v1','e2b_offline_control_v1')]:
 p=q/label;assert json.loads((p/'receipt.json').read_text())['exit_code']==0;retain(p,d/folder)
for p in [pathlib.Path(__file__),pathlib.Path('/tmp/audit_e2b_offline_control_v1.py')]:shutil.copyfile(p,d/'preparation'/p.name)
print('Retained both closed jobs including exact requests/outputs/grades/source snapshots and external tensor hashes; originals unchanged.')
