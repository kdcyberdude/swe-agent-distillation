from pathlib import Path
import hashlib,json,subprocess
R=Path('/home/kd/Desktop/proj/gemma_swe');C=R/'workstation_campaign'
source=Path('/tmp/root_capture_current_generation_v10.py').read_text().replace('generation_v10.py','generation_v11.py').replace('generation_v10.json','generation_v11.json')
target=Path('/tmp/root_capture_current_generation_v11.py')
with target.open('x') as file:file.write(source)
run=subprocess.run(['/usr/bin/python3',str(target)],capture_output=True,text=True)
print(run.stdout, end='')
assert run.returncode==0,run.stderr
path=C/'parallel_plan_v1.json';plan=json.loads(path.read_text())
proof=C/'current_actual_six_gpu_generation_v11.json';digest=hashlib.sha256(proof.read_bytes()).hexdigest()
plan['latest_actual_parallel_observation']=str(proof.relative_to(R));plan['latest_actual_parallel_observation_sha256']=digest
plan['automatic_queue_proofs']['actual_six_GPU_generation']=dict(path=str(proof.relative_to(R)),sha256=digest)
plan['six_gpu_drain']['missing']=['Capacity2 root-controlsV3 independent supplement and fresh original all6 cleanup/admission remain required. V2 runtime source-map mismatch is repaired using exactly the existing approved task snapshot/baseline hashes; no unknown extra sources accepted. Numerical replay4 still fails optimizer qualification.']
plan['six_gpu_drain']['prepared_root_external_controls_plan_path']='grpo_workstation_lab/experiments/BF16CONTEXT32KBACKWARD2/parent_external_controls_plan_v3.json'
plan['six_gpu_drain']['prepared_root_external_controls_plan_sha256']=hashlib.sha256((R/plan['six_gpu_drain']['prepared_root_external_controls_plan_path']).read_bytes()).hexdigest()
temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(plan,indent=2)+'\n');temp.replace(path)
for path in [C/'STATUS.md',C/'SCHEDULE.md',R/'grpo_workstation_lab/STATUS.md',R/'grpo_workstation_lab/PLAN.md',R/'openscience_workstation_lab/STATUS.md']:
    text=path.read_text();first,rest=text.split('Earlier entries below are historical.',1)
    first=first.replace('Concrete root-controlsV2 now binds', 'Root-controlsV2 was rejected because its exact receipt map omitted the already approved task snapshot/baseline supplements. Concrete root-controlsV3 now binds those exact supplemental hashes, rejects unknown extra sources, and retains')
    first=first.replace('adaptive V7 owners and effective telemetry bounds; independent review', 'adaptive V7 owners and effective telemetry bounds; independent review')
    path.write_text(first+'Earlier entries below are historical.'+rest)
registry_path=C/'registry.json';registry=json.loads(registry_path.read_text())
for track in registry['tracks']:
    if track['id']=='G1_GRPO_REPRODUCTION':track['next_gate']='Approve Capacity2 concrete root-controlsV3 with exact runtime task source supplements, then original all6 natural cleanup/fresh admission; numerical replay4 repair before optimizer/K6.'
temp=registry_path.with_suffix('.json.tmp');temp.write_text(json.dumps(registry,indent=2)+'\n');temp.replace(registry_path)
