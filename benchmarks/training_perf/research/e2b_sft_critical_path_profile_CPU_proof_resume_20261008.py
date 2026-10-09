"""Small stdlib inverse/interface and causal-parser proof; no actual traces/frameworks."""
import ast
from contextlib import nullcontext
import copy
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import e2b_sft_critical_path_profile_resume_20261008 as worker
import e2b_sft_critical_path_profile_readout_resume_20261008 as reader


def main():
    began=time.monotonic();checks=[]
    def passed(label,function):function();checks.append(label)
    def require(value):assert value
    def rejects(label,function):
        try:function()
        except ValueError:checks.append(label);return
        raise AssertionError('Accepted unsafe contract: '+label)
    def edit(value,key,replacement):out=copy.deepcopy(value);out[key]=replacement;return out
    source=(worker.ROOT/'benchmarks/training_perf/sft.py').read_text();fork=worker.fork_source(source)
    passed('exact original full source restored by four inverse seams',lambda:require(worker.inverse_source(fork)==source))
    passed('whole original AST inverse and no checkpoint/loss/DDP changes',lambda:require(ast.dump(ast.parse(worker.inverse_source(fork)),include_attributes=False)==ast.dump(ast.parse(source),include_attributes=False)))
    passed('only one explicit selected rank predicate',lambda:require(fork.count('profiled = args.profile and repetition == args.profile_repetition and rank in (1, 4)')==1))
    rejects('unexpected source rejects instrumentation',lambda:worker.fork_source(source.replace('        gradient_start = time.perf_counter()\n','')))
    prep=dict(default_off=True,dispatch_admitted=False,hold_reason='held',source_sha256={'original.py':'a'*64},sft_arguments=['--repeats','1','--profile'])
    plan={**prep,'default_off':False,'dispatch_admitted':True,'hold_reason':None,'source_sha256':{'original.py':'a'*64,'review.json':'b'*64},'root_source_admission':dict(path='review.json',sha256='b'*64)}
    passed('exact prospective root source additions accepted',lambda:worker.plan_contract(prep,plan))
    rejects('unexpected root field rejected',lambda:worker.plan_contract(prep,{**plan,'unknown':True}))
    rejects('changed original argv rejected',lambda:worker.plan_contract(prep,edit(plan,'sft_arguments',[])))
    rejects('replaced original source rejected',lambda:worker.plan_contract(prep,edit(plan,'source_sha256',{'original.py':'c'*64,'review.json':'b'*64})))
    class Tensor:
        shape=(1,16,1536);dtype='torch.bfloat16';device='cuda:1'
        def stride(self):return (24576,1536,1)
    MLP=type('Gemma4TextMLP',(),{'forward':lambda self,value,**kwargs:(value,kwargs),'hidden_size':1536,'intermediate_size':6144})
    modules=[MLP() for _ in range(35)];modules[-1].intermediate_size=12288
    policy=SimpleNamespace(named_modules=lambda:[(f'layer{i}.mlp',m) for i,m in enumerate(modules)])
    torch=SimpleNamespace(Tensor=Tensor,is_grad_enabled=lambda:True,profiler=SimpleNamespace(record_function=lambda label:nullcontext()))
    arithmetic=SimpleNamespace(phase='forward');before=[m.forward for m in modules];x=Tensor()
    registry=worker.install_annotations(policy,torch,arithmetic,1,1)
    passed('actual wrapper preserves positional kwargs/output object',lambda:require(modules[0].forward(x,test=7)==(x,{'test':7})))
    arithmetic.phase='backward';modules[-1].forward(x)
    passed('source phase and narrow/wide dimensions observed scalarly',lambda:require([r['source_phase'] for r in registry['module_calls']]==['forward','backward'] and registry['module_calls'][1]['properties']['intermediate_size']==12288))
    passed('unique call labels and no captured tensor instances',lambda:require(len({r['label'] for r in registry['module_calls']})==2 and all(not isinstance(v,Tensor) for r in registry['module_calls'] for v in r.values())))
    worker.restore_annotations(registry)
    passed('every original module method restored',lambda:require(registry['restored'] and all(m.forward==f for m,f in zip(modules,before))))
    rejects('unsupported actual module population fails before mutation',lambda:worker.install_annotations(SimpleNamespace(named_modules=lambda:[]),torch,arithmetic,1,1))
    with tempfile.TemporaryDirectory() as directory:
        worker.export_annotations(registry,Path(directory),1);observed=json.loads((Path(directory)/'rank1.critical-modules.json').read_text())
        passed('actual companion JSON serializes bounded metadata and restoration',lambda:require(observed['tensor_values_captured']==observed['tensor_references_retained']==0 and len(observed['module_calls'])==2))
    label='E2B/critical/rank1/update1/forward/call0/layer0.mlp/Gemma4TextMLP'
    def event(index,name,thread,start,end,external=None,sequence=None,fwd=None,cat='cpu_op'):
        return dict(index=index,name=name,category=cat,pid=100,thread=thread,start=start,end=end,duration=end-start,external=external,sequence=sequence,fwd_thread=fwd,correlation=None,device=None,stream=None)
    cpu=[event(0,label,10,0.,30.,cat='user_annotation'),event(1,'aten::mm',10,10.,20.,10,7,0),
        event(2,'MmBackward0',11,40.,70.,20,7,1),event(3,'aten::mm',11,45.,50.,21)]
    flows=[dict(id=900,ph='s',pid=100,thread=10,ts=10.),dict(id=900,ph='f',pid=100,thread=11,ts=40.)]
    runtime=[dict(event(0,'cudaLaunchKernel',10,11.,11.1,10),correlation=31),dict(event(1,'cudaLaunchKernel',11,46.,46.1,21),correlation=30)]
    kernels=[dict(event(0,'forward_kernel',7,15.,18.,10,cat='kernel'),pid=1,correlation=31),dict(event(1,'backward_kernel',7,49.,51.,21,cat='kernel'),pid=1,correlation=30)]
    call=dict(ordinal=0,label=label,module_name='layer0.mlp',module_class='Gemma4TextMLP',properties=dict(intermediate_size=6144),rank=1,repetition=1,source_phase='forward',grad_enabled=True,input_metadata=[])
    companion=dict(rank=1,module_calls=[call],tensor_values_captured=0,tensor_references_retained=0,original_methods_restored=True)
    bound,reasons,pairs=reader.flow_bindings(cpu,flows)
    passed('explicit cross-thread flow plus sequence and fwdthread binds',lambda:require(bound[2] is cpu[1] and not reasons and len(pairs)==1))
    outcome=reader.causal_profile(cpu,kernels,runtime,flows,companion)
    passed('separate strict60percent versus verified100percent coverage',lambda:require(outcome['coverage']['old_strict_same_thread_fraction']==.6 and outcome['coverage']['verified_direct_or_autograd_flow_fraction']==1. and not outcome['coverage']['old_strict_same_thread_gate_pass']))
    passed('original95percent threshold retained both routes',lambda:require(outcome['coverage']['target']==.95 and outcome['coverage']['verified_alternative_gate_pass'] is True and outcome['coverage']['temporal_only_promotion'] is False))
    passed('backward source proven by flow rather than outer time',lambda:require({g['route'] for g in outcome['groups']}=={'same_thread_module','verified_autograd_flow'}))
    missing=reader.flow_bindings(cpu,flows[:1])
    passed('missing flow finish stays unassigned',lambda:require(not missing[0] and missing[1]['missing_or_ambiguous_flow_endpoints']==1))
    duplicate=reader.flow_bindings(cpu,flows+[flows[0]])
    passed('duplicate flow start stays ambiguous',lambda:require(not duplicate[0]))
    wrong=copy.deepcopy(cpu);wrong[2]['sequence']=8
    passed('different forward sequence rejects cross-thread source',lambda:require(not reader.flow_bindings(wrong,flows)[0]))
    wrong=copy.deepcopy(cpu);wrong[2]['fwd_thread']=0
    passed('missing backward fwdthread rejects source',lambda:require(not reader.flow_bindings(wrong,flows)[0]))
    wrong=cpu+[dict(cpu[1],index=4)]
    passed('duplicate exact CPU endpoint remains ambiguous',lambda:require(not reader.flow_bindings(wrong,flows)[0]))
    unknown=reader.causal_profile(cpu,kernels,runtime+[runtime[1]],flows,companion)
    passed('ambiguous runtime correlation enters conservative denominator',lambda:require(unknown['coverage']['verified_direct_or_autograd_flow_fraction']==.6 and unknown['unknown_kernel_counts']['missing_or_ambiguous_same_host_runtime_correlation']==1))
    disjoint=copy.deepcopy(cpu);disjoint[3]['thread']=12
    unknown=reader.causal_profile(disjoint,kernels,runtime,flows,companion)
    passed('unrelated engine thread cannot inherit backward parent',lambda:require(unknown['coverage']['verified_direct_or_autograd_flow_fraction']==.6))
    scene=copy.deepcopy(cpu);scene.append(event(4,'E2B/critical/rank1/update1/backward/call1/layer1.mlp/Gemma4TextMLP',11,44.,52.,cat='user_annotation'))
    comp=copy.deepcopy(companion);comp['module_calls'].append(dict(call,ordinal=1,label=scene[4]['name'],module_name='layer1.mlp',source_phase='backward',properties=dict(intermediate_size=12288)))
    replay=reader.causal_profile(scene,kernels,runtime,flows,comp)
    passed('actual backward-phase forward module labeled replay independently',lambda:require(any(g['phase']=='checkpoint_forward_replay' and g['route']=='same_thread_module' for g in replay['groups'])))
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'tiny.trace.json';path.write_text(json.dumps(dict(traceEvents=[dict(ph='X',cat='cpu_op',name='aten::mm',pid=100,tid=10,ts=1.,dur=2.,args={'External id':4,'Sequence number':9,'Fwd thread id':0}),dict(ph='s',cat='fwdbwd',id=90,pid=100,tid=10,ts=1.)])))
        parsed=reader.compact_events(reader.trace_events(path),100)
        passed('actual streaming trace parser preserves ids seq fwdthread flows',lambda:require(parsed[0][0]['external']==4 and parsed[0][0]['sequence']==9 and parsed[0][0]['fwd_thread']==0 and len(parsed[3])==1))
        rejects('foreign host process rejected',lambda:reader.compact_events(reader.trace_events(path),101))
    for module in (worker,reader):
        command=[sys.executable,str(Path(module.__file__)),'--plan',str(worker.PREP),'--output','/tmp/unused_critical_profile']
        if module is reader:command+=['--rank','1']
        observed=json.loads(subprocess.run(command,check=True,capture_output=True,text=True,timeout=5).stdout)
        passed('positive real default off CLI '+module.__name__,lambda observed=observed:require(observed==dict(status='DEFAULT_OFF',framework_imports=0,GPU_calls=0,payload_reads=0)))
    passed('neither proof imports framework GPU model',lambda:require(not any(n.startswith(('torch','triton','transformers','numpy','safetensors')) for n in sys.modules)))
    output=worker.HERE/'e2b-sft-critical-path-profile-resume-20261008-CPU-proof-v1.json'
    result=dict(schema='e2b_sft_critical_path_profile_CPU_proof_v1',status='PASS',check_count=len(checks),checks=checks,
        seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CPU_affinity=[47],
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(worker.__file__),Path(reader.__file__),Path(__file__))},
        framework_imports=0,GPU_calls=0,actual_new_results_read=False,actual_trace_payloads_read=False,
        coverage_limit='Exact source inverse, positive default-off real CLI, fake35-module actual observer/interface, tiny raw parser and unique/ambiguous/disjoint causal joins. Actual root archive/loss/runtime/large trace resources remain for prospective admitted runs.')
    with output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),seconds=result['seconds'],sha256=hashlib.sha256(output.read_bytes()).hexdigest())))


if __name__=='__main__':main()
