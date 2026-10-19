import json,pathlib,shutil,sys
sys.path.insert(0,'/tmp');from retain_inference_evidence import retain
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';q=root/'benchmarks/results/training_perf/gpu_queue/jobs'
for label,folder in [('adk-e2b-32k-api-engine-seed-control-native030-20261016-v3','e2b_engine_seed_v3'),('adk-31b-32k-native-reference-screen-20261016-v1','31b_native_reference_v1')]:
 job=q/label;assert json.loads((job/'receipt.json').read_text())['exit_code']==0;retain(job,d/folder/'queue');run=pathlib.Path(json.loads((job/'worker/campaign_location.json').read_text())['directory']);retain(run,d/folder/'run')
for p in [pathlib.Path(__file__),pathlib.Path('/tmp/audit_e2b_engine_seed_control_v3.py'),pathlib.Path('/tmp/audit_31b_reference_screen_v1.py')]:shutil.copyfile(p,d/'preparation'/p.name)
print('Retained both closed Gemma controls and independent auditors; originalfailed/historical bytes remain intact.')
