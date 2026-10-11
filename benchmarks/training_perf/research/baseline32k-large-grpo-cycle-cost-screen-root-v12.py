"""Held original learner correspondence; actual native calibration gates admission."""
from pathlib import Path
from types import CodeType,FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-root-v11')
worker=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v12')
HERE,link=prior.HERE,prior.link
def route(code):
    def item(value):
        if isinstance(value,CodeType):return route(value)
        if isinstance(value,tuple):return tuple(item(part) for part in value)
        return value.replace('cost-screen-controller-v11.py','cost-screen-controller-v12.py').replace(
            'first-wave-passive-learner-boundaries-q-diagnostic-v11','first-wave-passive-learner-KV-q-diagnostic-v12') if isinstance(value,str) else value
    return code.replace(co_consts=tuple(item(value) for value in code.co_consts))
def calibrated_native():
    receipt=worker.read(worker.NATIVE_KV/'receipt.json')
    calibration=worker.read(worker.NATIVE_KV/'worker/native-KV-calibration.json')
    worker.require(receipt['exit_code']==0 and not receipt['timed_out']
        and calibration['layer_attribution_admitted']
        and all(calibration[key] for key in ('native_control_q_reproduced','actual_initial_cache_hits_match_control',
            'native_final_hidden_matches_control','native_postsoftcap_sampler_matches_control')),
        'Actual closed native KV observation reproduces original q/sampler/hidden/cache; no failed auxiliary attribution')
    return calibration
raw_write=prior.raw_write
def final_write(path,value):
    if path==worker.PREP:
        value['decision']='Retain actual original full1646 learner layer0 postnorm/RoPE K and postnorm V, compare only to calibrated passive native cache at1609; unchanged original learner M128 q/finalhidden and rejection gates.'
        value['cost_decision']='300s all-six Q-only observer; original6/HEAD10 body and actual first-wave real rows. NoBackward/AVG/Adam/newrollouts; native394/full1646 projection-shape distinction remains.'
        value['passive_temporal_observation']['scope']='Six original no-grad first-wave forwards; no sustained MFU, learner update or complete cycle.'
    return raw_write(path,value)
inherited_helpers=dict(prior.inherited_helpers,write=final_write)
inherited_write=FunctionType(route(prior.inherited_write.__code__),dict(prior.inherited_write.__globals__,worker=worker,helpers=inherited_helpers,__file__=__file__),prior.inherited_write.__name__)
read=FunctionType(prior.read.__code__,dict(prior.read.__globals__,worker=worker),prior.read.__name__)
def write(path,value):
    if path==worker.PREP:
        calibrated_native()
        value['no_grad_eval_guard_repair']=read(HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v6.json')['no_grad_eval_guard_repair']
        value['passive_learner_KV_observer']=dict(rank=1,original_full_row_tokens=1646,prediction_position=1609,
            action_position=1610,token_id=100,original_backend='gemma_tiled_efficient_training_v4',
            original_backend_delegated_once=True,original_backend_restored_on_q_rejection=True,
            original_q_mean_limit=.02,original_q_max_limit=.10,control_repeatability_q_max_abs=1e-4,
            native_counterpart_job=str(worker.NATIVE_KV),calibration=link(worker.NATIVE_KV/'worker/native-KV-calibration.json'),
            attribution_requires_native_and_learner_repeatability=True,learner_gradient_qualified=False)
        paths=[Path(__file__),worker.ENTRY,HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v12.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v12.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v12.json',
            Path(prior.__file__),prior.worker.ENTRY,HERE/'baseline32k-large-grpo-cycle-cost-screen-controller-v11.py',
            HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v11.py',HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v11.json',
            prior.worker.PREP,worker.NATIVE_INPUT,HERE/'baseline32k-large-grpo-native-KV-PREP-v1.json',
            worker.NATIVE_KV/'receipt.json',worker.NATIVE_KV/'worker/result.json',worker.NATIVE_KV/'worker/native-KV-calibration.json',
            worker.NATIVE_KV/'worker/native-layer0-KV-witness.json',worker.NATIVE_KV/'worker/native-body-witness.json',
            worker.NATIVE_KV/'worker/target-prefix-cache.json',HERE/'baseline32k-large-grpo-embedding-row-CPUreference-v1.json',
            worker.ROOT/'grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v4.py']
        paths += [HERE/('baseline32k-large-grpo-cycle-cost-screen-'+suffix) for suffix in
            ('worker-v5.py','root-v5.py','worker-v6.py','root-v6.py','worker-v9.py','worker-v10.py','controller-v10.py',
                'root-v10.py','CPUproof-v10.py','CPUproof-v10.json','PREP-v10.json')]
        paths += [worker.HEAD_CONTROL/'receipt.json',worker.CONTROL/'receipt.json']
        paths += [worker.HEAD_CONTROL/f'worker/rank{rank}.head.json' for rank in range(6)]
        paths += [worker.CONTROL/f'worker/rank{rank}.parity.json' for rank in range(6)]
        value['source_sha256'].update({str(path.resolve()):link(path)['sha256'] for path in paths})
    return inherited_write(path,value)
def route_import(name):return worker if name=='baseline32k-large-grpo-cycle-cost-screen-worker-v1' else __import__(name)
namespace=dict(prior.namespace,__import__=route_import,read=read,write=write)
prepare=FunctionType(prior.prepare.__code__,namespace,prior.prepare.__name__)
replacements={'root-review-v11.json':'root-review-v12.json','manifest-v11.json':'manifest-v12.json'}
code=prior.admit.__code__.replace(co_consts=tuple(replacements.get(value,value) if isinstance(value,str) else value for value in prior.admit.__code__.co_consts))
original_admit=FunctionType(code,namespace,prior.admit.__name__)
def admit():
    calibrated_native()
    return original_admit()
if __name__=='__main__':
    control=prior.prior.prior.prior.prior.prior
    parser=control.argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--prepare',type=Path);action.add_argument('--admit',action='store_true');args=parser.parse_args()
    if args.prepare is None and not args.admit:print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        assert control.os.environ.get('CUDA_VISIBLE_DEVICES')=='' and control.os.sched_getaffinity(0)==({45} if args.prepare else {46})
        control.resource.setrlimit(control.resource.RLIMIT_AS,(2*2**30,2*2**30));control.signal.alarm(120)
        print(namespace['json'].dumps(prepare(args.prepare.resolve()) if args.prepare else admit()))
