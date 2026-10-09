"""CPU-only entire selected-source inverse and combined namespace proof."""
import ast, hashlib, importlib.util, inspect, json, os, pathlib, subprocess, sys, time
H=pathlib.Path(__file__).resolve().parent
PREFIX='sft31-current-raw-local-and-attention-capture-resume-20261009-'
sys.path.insert(0,str(H))
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def inverse(source,seams):
    for before,after in reversed(seams):
        assert source.count(after)==1
        source=source.replace(after,before,1)
    return source
began=time.monotonic();m=load(H/(PREFIX+'entry-v1.py'),'combined_source_gate');c=load(H/(PREFIX+'controller-v1.py'),'combined_controller_gate')
assert sha(pathlib.Path(m.__file__))=='aae514ff8628c141c490617e5419061d72c1800820c2f44e6cfd654d7dfe3af2'
source=(m.ROOT/'benchmarks/training_perf/sft.py').read_text()
install='        if repetition == 1:\n            _diagnostic_install(policy, parameters, parameter_names, rank, args.output, repetition, batch_index, schedule.hashes[batch_index], adapter_digest(), data["global_target_tokens"])\n'
original_timing='"diagnostic_timing": bool((args.profile and args.profile_repetition > 0) or (args.capture_attention and args.capture_repetition > 0)),'
for arm in ('control','candidate'):
    changed=m.training_source(source,arm);ast.parse(changed)
    assert changed.count(install)==1 and changed.replace(install,'',1).replace('"diagnostic_timing": True,',original_timing,1)==m.prior.training_source(source,arm)
    assert changed.index('optimizer.zero_grad(set_to_none=True)')<changed.index(install)<changed.index('loss.backward()')<changed.index('optimizer.step()')
outer=inspect.getsource(m.prior.original.run);changed=m.raw_outer_source(outer);ast.parse(changed)
assert inverse(changed,(("    globals_['_raw_training_ready']=_raw_training_ready","    globals_['_raw_training_ready']=_raw_training_ready\n    globals_['_diagnostic_install']=_diagnostic_install"),("'ENDPOINTS':{'control':6,'candidate':6}","'ENDPOINTS':{'control':1,'candidate':1}")))==m.prior.raw_outer_source(outer)
main=inspect.getsource(m.prior.original.load_prior().main);changed=m.route_main_source(main);ast.parse(changed)
assert inverse(changed,(("    namespace['_raw_training_ready']=_raw_training_ready","    namespace['_raw_training_ready']=_raw_training_ready\n    namespace['_diagnostic_install']=_diagnostic_install"),("TimeoutError('Declared600s held raw-resident rank')","TimeoutError('Declared150s complete diagnostic rank')"),("    signal.alarm(600)\n","    # Whole150s alarm was installed before admission.\n")))==m.prior.route_main_source(main)
changed=c.controller_source();ast.parse(changed);assert inverse(changed,c.CONTROLLER_SEAMS)==c.old.controller_source()
# Plugin interfaces and their already-executed cheap source proofs are joined; no duplicate tensor tests.
plugins=[('sft31-current-raw-pilot-rejection-diagnostic-resume-20261009-capture-v1.py','764ba9ca184a7d8e17f5bc430ccae4c99ab699038c20fbb49a364e8861a36ae6'),('sft31-current-attention8-qualified-fixture-resume-20261009-capture-v1.py','9fc63ca306edd32ca05131f08565d9453a60468dc43897f6cfcf411589f39a49')]
for name,digest in plugins:
    path=H/name;assert sha(path)==digest;ast.parse(path.read_text());module=load(path,'source_only_'+name);signature=inspect.signature(module.install);assert list(signature.parameters)==['policy','output','rank','mode','root_admitted'] and signature.parameters['root_admitted'].default is False
for name in ('entry-v1.py','controller-v1.py'):
    output=subprocess.check_output(['/usr/bin/python3',str(H/(PREFIX+name))],text=True);assert json.loads(output)==dict(default_off=True,framework_imports=0,GPU_calls=0)
assert not any(name in sys.modules for name in ('torch','transformers','vllm'))
out={'status':'PASS_COMBINED_DIAGNOSTIC_SOURCE_NAMESPACE_CONTRACT','schema':'combined_update1_capture_source_proof_v1','entry_SHA256':sha(pathlib.Path(m.__file__)),'controller_SHA256':sha(pathlib.Path(c.__file__)),'both_arm_entire_training_source_inverse':True,'complete_outer_main_controller_inverses':True,'capture_after_reset_zero_digest_before_forward':True,'original_backward_clip_Adam_FSDP_math_storage_unchanged':True,'original_mask_schedule_first_batch_and_shared_Adam1':True,'plugin_interfaces_default_off_source_SHA_joined':True,'framework_imports':0,'GPU_calls':0,'CPU_affinity':sorted(os.sched_getaffinity(0)),'seconds':time.monotonic()-began,'scope':'Source and namespace gate only; real leases/captures/optimizer steps/cleanup await bounded GPU run; no numerical/quality/performance promotion'}
p=H/(PREFIX+'source-proof-result-v1.json');assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
