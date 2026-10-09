"""Reapply tiny exact archive proof to fresh paths, adding affinity negatives."""
import ast
import hashlib
from pathlib import Path

PRIOR=Path(__file__).with_name('grpo31_genuine_readout_cpu_proof_resume_20261008.py')
_tree=ast.parse(PRIOR.read_text());SEAMS=dict(reader=0,result=0,tree=0,affinity_checks=0,job=0,worker=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and node.value=='grpo31_genuine_readout_resume_20261008.py':
        node.value='grpo31_genuine_readout_v2_resume_20261008.py';SEAMS['reader']+=1
    if isinstance(node,ast.Constant) and node.value=='grpo31-genuine-episode-resume-20261008-readout-cpu-proof-v1.json':
        node.value='grpo31-genuine-episode-resume-20261008-readout-cpu-proof-v2.json';SEAMS['result']+=1
    if isinstance(node,ast.Constant) and node.value=='benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v3':
        node.value='benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v4';SEAMS['job']+=1
    if isinstance(node,ast.Constant) and node.value=='grpo31_genuine_supervisor_v2_resume_20261008.py':
        node.value='grpo31_genuine_supervisor_v3_resume_20261008.py';SEAMS['worker']+=1
    if isinstance(node,ast.Assign) and ast.unparse(node)=='tree = ast.parse(READER.read_text())':
        node.value=ast.parse('copy.deepcopy(r._tree)',mode='eval').body;SEAMS['tree']+=1
    if isinstance(node,ast.FunctionDef) and node.name=='main':
        for index,statement in enumerate(node.body):
            if isinstance(statement,ast.Expr) and ast.unparse(statement).startswith("check('no_framework_imports'"):
                node.body[index:index]=ast.parse("""
assigned=list(range(8));binding=dict(workers=[dict(CPU_affinity=assigned) for _ in range(3)])
check('actual_three_summary_resident_affinities_pass',r.service_affinity_gate(binding,dict(service_CPUs=assigned)) is None)
bad=copy.deepcopy(binding);bad['workers'][1]['CPU_affinity']=list(range(48))
reject('one_summary_worker_unbounded_affinity_fail',lambda:r.service_affinity_gate(bad,dict(service_CPUs=assigned)))
reject('duplicate_declared_service_CPU_fail',lambda:r.service_affinity_gate(binding,dict(service_CPUs=[0]*8)))
props=dict(CPU_affinity=[46,47]);owner=dict(invocation_id='new-owned-epoch');manifest=dict(bounded_attempt_index=0)
ep=Path('/synthetic/new-episode');w=dict(manifest_path=str(ep/'manifest.json'),artifact_root=str(ep),
    CPU_affinity=[46,47],CUDA_VISIBLE_DEVICES='',CPU_thread_environment=dict(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'),
    episode_timeout_seconds=1800,retry_count=0,bounded_attempt_index=0,requested_attempt_index=0,planned_attempts=6,invocation_id='new-owned-epoch')
check('exact_actual_episode_preguard_affinity_env_pass',r.episode_affinity_gate(w,props,owner,manifest,ep) is None)
reject('episode_wrong_owner_epoch_fail',lambda:r.episode_affinity_gate(dict(w,invocation_id='old'),props,owner,manifest,ep))
reject('episode_extra_affinity_fail',lambda:r.episode_affinity_gate(dict(w,CPU_affinity=list(range(48))),props,owner,manifest,ep))
reject('episode_thread_env_changed_fail',lambda:r.episode_affinity_gate(dict(w,CPU_thread_environment=dict(OMP_NUM_THREADS='48')),props,owner,manifest,ep))
reject('episode_original1800_reduced_fail',lambda:r.episode_affinity_gate(dict(w,episode_timeout_seconds=900),props,owner,manifest,ep))
""").body;SEAMS['affinity_checks']+=1;break
if any(v!=1 for v in SEAMS.values()):raise ValueError('Exact focused proof append seams differ')
exec(compile(ast.fix_missing_locations(_tree),str(PRIOR),'exec'),globals())
