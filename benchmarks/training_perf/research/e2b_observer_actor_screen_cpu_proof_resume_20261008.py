"""New actor-only route/cap/default-off proof; no actor or HTTP work."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import e2b_observer_actor_screen_resume_20261008 as worker


def main():
    began=time.monotonic();os.sched_setaffinity(0,{36,37});checks=[]
    def check(n,v):
        if not v:raise AssertionError(n)
        checks.append(n)
    def rejects(n,fn):
        try:fn()
        except ValueError:check(n,True)
        else:raise AssertionError(n)
    packet=json.loads((worker.HERE/'e2b-grpo-eight-request-resume-20261008-packet-v1.json').read_text())
    argv=worker.actor_command(packet)
    old=[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(worker.HERE/'e2b_actor_chat_entry_v1.py'),
        *packet['actor']['argv'][1:],*packet['actor_overrides'],'--lora-modules',
        packet['identity']['actor_alias']+'='+packet['initial_adapter']['directory']]
    i=argv.index('--worker-extension-cls')+1;back=list(argv);back[i]=old[i]
    check('actor_argv_inverse_only_declared_observer_class',back==old and len(argv)==len(old))
    check('original_eager_FP32head_TP1_LoRA_body_unchanged',all(v in argv for v in
        ('--enforce-eager','--no-async-scheduling','--hf-overrides','--enable-lora','--tensor-parallel-size')))
    bad=copy.deepcopy(packet);bad['actor_overrides'][bad['actor_overrides'].index('--worker-extension-cls')+1]='foreign'
    rejects('foreign_original_class_rejected',lambda:worker.actor_command(bad))
    bad=copy.deepcopy(packet);bad['actor_overrides']+=['--worker-extension-cls','foreign']
    rejects('repeated_observer_class_rejected',lambda:worker.actor_command(bad))
    rejects('unadmitted_plan_rejected_before_source_or_model_reads',lambda:worker.preflight(
        {'schema':'e2b_observer_actor_screen_plan_v1','dispatch_admitted':False,'default_off':True}))
    check('5CPU_split50RAM30000MiB_230worker240external',worker.BUDGET=={'CPU_threads':5,'actor_threads':4,
        'parent_threads':1,'RAM_GiB':50,'GPU_added_MiB':30000,'worker_seconds':230,'external_seconds':240,
        'actor_ready_seconds':75,'request_timeout_seconds':60,'cleanup_reserve_seconds':10})
    source=Path(worker.__file__).read_text();tree=ast.parse(source);run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    code=ast.unparse(run)
    for n,v in {
        'only_GPU0_inherited_lease': 'inherited_leases((0,))' in code,
        'actual5_cores_actor4_parent1': 'allocation[:4]' in code and 'allocation[4:]' in code,
        'GPU0_owner_start_boot_guards':'process_identity' in code and 'check_owners(parent, [0]' in code,
        'PDEATH_and_subreaper_owned_cleanup':'prctl(36, 1, 0, 0, 0)' in code and 'child_caps(actor_cores, parent)' in code
            and 'stop_owned((process,))' in code,
        'cleanup_reserve_and_timeout_guards':'time.monotonic() - began < 220' in code and 'signal.alarm(230)' in code,
        'original512_promptseed_only_nonce_new':'request = {**body' in code and '512, arm' in code,
        'quiet_public_prefix_reset_requires_true': "reset.get('success') is True" in code and "http('/reset_prefix_cache', {}, 10)" in code,
        'one_token_lazy_adapter_activation_explicit': "'max_tokens': 1" in code and 'e2b_resident_adapter_witness' in code,
        'realized_FP32head_and_resident_bytes':'check_realized(runtime)' in code and "resident['actual_nonzero_B_bytes_loaded'] is True" in code,
        'current_tokenize_equals_retained_ids': "tokenized['tokens'] == old['tokens']" in code,
        'actual_committed_terminal_HTTP_q_alignment':'validate_committed(witness)' in code and 'parse_chat(request, response, terminal)' in code
            and "[s['sampling_logprob'] for s in witness['steps']] == scores" in code,
        'no_learner_episode_reward_quality_promotion':"'learner_launched': False" in code and "'real_episode_or_grader_launched': False" in code
            and "'optimizer_updates': 0" in code and "'automatic_promotion': False" in code,
        'failures_saved_before_nonzero_exit': "status='FAILURE_RETAINED'" in code and "record['status'] == 'THREE_ARM_OBSERVER_REPLAY_RETAINED'" in code,
        'no_torch_or_CUDA_import_in_controller':not any(isinstance(n,(ast.Import,ast.ImportFrom)) and
            any(a.name in ('torch','triton','vllm') for a in n.names) for n in ast.walk(tree)),
    }.items():check(n,v)
    default=subprocess.run([sys.executable,str(Path(worker.__file__))],capture_output=True,text=True,check=True)
    check('defaultoff_noGPU_HTTP_framework',json.loads(default.stdout)=={'dispatch_admitted':False,
        'GPU_calls':0,'HTTP_calls':0,'framework_imports':0})
    prior=json.loads((worker.HERE/'e2b-batched-sampler-observer-resume-20261008-CPU-proof-v1.json').read_text())
    check('actual56_batch_and_callback_source_proof_reused',prior['status']=='PASS' and prior['check_count']==56
        and prior['source_sha256'][str(worker.HERE/'e2b_batched_sampler_observer_resume_20261008.py')]
            ==hashlib.sha256((worker.HERE/'e2b_batched_sampler_observer_resume_20261008.py').read_bytes()).hexdigest())
    check('no_framework_or_model_imported',not any(n in sys.modules for n in ('torch','numpy','vllm','triton')))
    result={'schema':'e2b_observer_actor_screen_CPU_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(worker.__file__),Path(__file__).resolve())},
        'reused_observer_CPU_proof':{'path':str(worker.HERE/'e2b-batched-sampler-observer-resume-20261008-CPU-proof-v1.json'),
            'sha256':hashlib.sha256((worker.HERE/'e2b-batched-sampler-observer-resume-20261008-CPU-proof-v1.json').read_bytes()).hexdigest()},
        'CPU':{'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'affinity':sorted(os.sched_getaffinity(0))},'GPU_calls':0,'HTTP_calls':0,'framework_imports':0,
        'actual_new_probe_results_read':False,'scope':'Source/actualpacket argv inverse and defaultoff/guard route; no live actor, HTTP, GPU, reward or whole synthetic lifecycle.'}
    with (worker.HERE/'e2b-observer-actor-screen-resume-20261008-CPU-proof-v1.json').open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'seconds':result['CPU']['seconds']}))


if __name__=='__main__':main()
