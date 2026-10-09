"""Same strict prospective readout; fresh v4 paths and actual affinity proofs."""
import ast
import hashlib
from pathlib import Path

PRIOR=Path(__file__).with_name('grpo31_genuine_readout_resume_20261008.py')
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='f76e4d75cf0287ad7bdaea7084f1be80ee4c3820ff062183c6ce8178dcea6468':
    raise ValueError('Frozen genuine original readout changed')


def service_affinity_gate(binding_row,attempt):
    assigned=attempt['service_CPUs']
    if len(assigned)!=8 or len(set(assigned))!=8 or not binding_row['workers'] or any(w['CPU_affinity']!=assigned for w in binding_row['workers']):
        raise ValueError('Every actual resident worker needs exact exec affinity')


def episode_affinity_gate(witness,properties,owner,manifest,episode_out):
    expected=dict(manifest_path=str(episode_out/'manifest.json'),artifact_root=str(episode_out),
        CPU_affinity=properties['CPU_affinity'],CUDA_VISIBLE_DEVICES='',
        CPU_thread_environment=dict(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'),
        episode_timeout_seconds=1800,retry_count=0,bounded_attempt_index=0,requested_attempt_index=0,
        planned_attempts=6,invocation_id=owner['invocation_id'])
    if witness!=expected or len(properties['CPU_affinity'])!=2 or manifest['bounded_attempt_index']!=0:
        raise ValueError('Actual preguard episode process controls differ')


_tree=ast.parse(PRIOR.read_text())
REPLACEMENTS={
    'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v3':
        'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v4',
    'grpo31-genuine-episode-resume-20261008-admitted-plan-v3.json':'grpo31-genuine-episode-resume-20261008-admitted-plan-v4.json',
    'grpo31-genuine-episode-resume-20261008-preparation-v2.json':'grpo31-genuine-episode-resume-20261008-preparation-v3.json',
    'grpo31-genuine-episode-resume-20261008-manifest-preparation-v2.json':'grpo31-genuine-episode-resume-20261008-manifest-preparation-v3.json',
    'grpo31-genuine-episode-resume-20261008-readout-preparation-v1.json':'grpo31-genuine-episode-resume-20261008-readout-preparation-v2.json',
    'grpo31-genuine-episode-resume-20261008-readout-admitted-plan-v2.json':'grpo31-genuine-episode-resume-20261008-readout-admitted-plan-v3.json',
    'grpo31_genuine_supervisor_v2_resume_20261008.py':'grpo31_genuine_supervisor_v3_resume_20261008.py',
}
SEAMS={k:0 for k in REPLACEMENTS};SEAMS.update(service_affinity=0,episode_affinity=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
    if isinstance(node,ast.FunctionDef) and node.name=='assess':
        service_loop=next(n for n in node.body if isinstance(n,ast.For) and ast.unparse(n.iter)=="('acting', 'summary')")
        service_loop.body += ast.parse("service_affinity_gate(binding[name],attempt)").body;SEAMS['service_affinity']+=1
        for index,statement in enumerate(node.body):
            if isinstance(statement,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='owner' for t in statement.targets):
                node.body[index+1:index+1]=ast.parse("episode_affinity_gate(read(episode_out/'actual-pre-episode-controls.json'),properties,owner,manifest,episode_out)").body
                SEAMS['episode_affinity']+=1;break
if any(n!=1 for n in SEAMS.values()):raise ValueError('Exact fresh reader paths/affinity gates differ')
exec(compile(ast.fix_missing_locations(_tree),str(PRIOR),'exec'),globals())
