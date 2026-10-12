"""CPU45 real private routes and tiny represented BF16 layout test; no model/AP."""
import ast
import contextlib
from datetime import datetime,timezone
import importlib.util
import io
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import FunctionType,SimpleNamespace
root=__import__('baseline32k-large-grpo-past-row-window20-root-v1')
observer=root.native.observer

def main():
    root.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45/no GPU visibility')
    signal.alarm(60);start=time.monotonic();checks=[]
    def check(value,label):root.require(value,label);checks.append(label)
    check(observer.source==observer.previous.revised,
        'Whole earned60 past callback source unchanged; only exact private input-observer helpers wrap once')
    config=root.read(root.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json')['text_config']
    check(config['num_hidden_layers']==60 and config['num_kv_shared_layers']==0
        and config['layer_types'][20]=='sliding_attention' and config['sliding_window']==1024,
        'Actual layer20 local producer/zero shared layers; no use of21/25window as replacement')
    for name in ('install','uninstall','KV_install','KV_uninstall','KV_run','host_run'):
        actual=getattr(root.native,name);old=getattr(root.native.stage_prior,name)
        check(actual.__code__==old.__code__ and actual.__globals__ is vars(root.native),
            'Exact original native callback with private globals '+name)
    check(root.native.KV_install.__globals__['retain_KV'] is root.native.retain_KV,
        'Actual original sampler installation routes postforward token receipt')
    check(root.native.depth_run_native.__code__==root.native.stage_prior.depth_run_native.__code__
        and root.native.depth_run_native.__globals__['KV_run'] is root.native.KV_run,
        'Private compiled original native closure reaches exact new callback globals')
    check(root.worker.observed_parity.__code__==root.worker.stage_prior.observed_parity.__code__
        and root.worker.observed_parity.__globals__['observer'] is observer,
        'Actual original resident binding/scoped parity code, only passive observer route')
    check(root.worker.run.__code__==root.worker.stage_prior.run.__code__
        and root.worker.screen.__code__==root.worker.stage_prior.screen.__code__
        and root.worker.scoped_parity.__code__==root.worker.stage_prior.scoped_parity.__code__,
        'Exact full learner run/screen/q/collective code, no arithmetic or objective change')
    controller=root.learner_controller;original=controller.stage_prior.main
    check(controller.main.__code__==original.__code__
        and controller.main.__globals__==dict(original.__globals__,WORKER=controller.WORKER)
        and controller.WORKER==root.worker.ENTRY,'Actual whole controller globals preserved with new WORKER only')
    for name in ('admission','queue_sources','rank_leases'):
        scope=getattr(root.worker,name).__globals__
        check(scope is root.worker.capacity_namespace and scope['ENTRY']==root.worker.ENTRY
            and scope['PREP']==root.worker.PREP and scope['AP']==root.worker.AP,
            'Actual original helper new source/authority/lease namespace '+name)
    argv=list(sys.argv)
    class Frontier(Exception):pass
    try:
        sys.argv=[str(controller.__file__)];output=io.StringIO()
        with contextlib.redirect_stdout(output):controller.main()
        check('"default_off":true' in output.getvalue(),'Actual public controller default-off parser')
        with tempfile.TemporaryDirectory(prefix='past-parser-CPU-') as temp:
            forbidden=Path(temp)/'must-not-create';reached=[]
            sys.argv=[str(controller.__file__),'--run','--output',str(forbidden)]
            def spec_from_file_location(name,path):
                check(Path(path)==root.worker.ENTRY,'Actual public --run exact worker source')
                spec=importlib.util.spec_from_file_location(name,path);loader=spec.loader
                def execute(module):
                    loader.exec_module(module)
                    check(module.ENTRY==root.worker.ENTRY and module.PREP==root.worker.PREP and module.AP==root.worker.AP,
                        'Actual source loader new protected endpoints')
                    tree=ast.parse(__import__('inspect').getsource(controller.main))
                    attributes={node.attr for node in ast.walk(tree) if isinstance(node,ast.Attribute)
                        and isinstance(node.value,ast.Name) and node.value.id=='worker'}
                    check(all(hasattr(module,name) for name in attributes),'Every actual controller-used worker attribute present')
                    try:module.admission(module.AP)
                    except FileNotFoundError:check(True,'Actual unminted AP rejected before output/GPU')
                    else:raise AssertionError('Unexpected authority exists during held proof')
                    def frontier(path):reached.append(path);raise Frontier()
                    module.admission=frontier
                spec.loader=SimpleNamespace(create_module=loader.create_module,exec_module=execute);return spec
            namespace=dict(controller.main.__globals__,importlib=SimpleNamespace(util=SimpleNamespace(
                spec_from_file_location=spec_from_file_location,module_from_spec=importlib.util.module_from_spec)))
            invoke=FunctionType(controller.main.__code__,namespace,controller.main.__name__)
            try:invoke()
            except Frontier:pass
            else:raise AssertionError('Actual public parser bypassed admission frontier')
            check(reached==[root.worker.AP] and not forbidden.exists(),'Actual --run reaches AP before fork/model/output; CPU sentinel only')
    finally:sys.argv[:]=argv
    check('torch' not in sys.modules and 'vllm' not in sys.modules,'Source/parser frontier no framework import')
    fixture=dict(prompt_token_ids=list(range(1610)))
    identity=root.native.token_identity([1430,1431],[1430,1431],fixture,1216,394)
    check(identity['actual_model_input_identity_checked'],'Exact actual batch token/position pure contract pass')
    for positions,tokens,computed,scheduled in (([1429,1431],[1430,1431],1216,394),
        ([1430,1431],[1430,1430],1216,394),([1430,1431],[1430,1431],1215,395)):
        try:root.native.token_identity(positions,tokens,fixture,computed,scheduled)
        except ValueError:pass
        else:raise AssertionError('Mismatched token/position/cache context accepted')
    check(True,'Position/token/context mismatch rejected; originalguard not weakened')
    import torch
    torch.set_num_threads(1)
    with torch.no_grad(),tempfile.TemporaryDirectory(prefix='past-layout-CPU-') as temp:
        segment=SimpleNamespace(input_ids=list(range(1646)));config=dict(output=temp,fixture=fixture)
        for index in (20,5):
            shape=observer.geometry(index);D,H,B=shape['D'],shape['KV'],shape['block_tokens']
            # Distinct noncontiguous actual physical blocks, tiny metadata fixture only.
            table=torch.arange(101,-1,-1,dtype=torch.int32).reshape(1,-1)
            slots=table[0,torch.arange(1216,1610)//B].long()*B+torch.arange(1216,1610)%B
            metadata=SimpleNamespace(seq_lens=torch.tensor([1610]),num_actual_tokens=394,slot_mapping=slots,block_table=table)
            query=torch.zeros((394,32,D),dtype=torch.bfloat16);key=torch.zeros((394,H,D),dtype=torch.bfloat16);value=key.clone()
            cache=torch.zeros((102,H,B,2*D),dtype=torch.bfloat16)
            for position in observer.POSITIONS:
                row=position-1216;query[row].fill_(position-1400);key[row].fill_(row);value[row].fill_(-row)
                block,offset=divmod(int(slots[row]),B);cache[block,:,offset,:]=torch.cat((key[row],value[row]),dim=-1)
            rows=observer.native_inputs(torch,index,config,metadata,query,key,value,cache)
            observer.namespace['_native_outputs'](torch,index,config,rows,query)
            check([row['position'] for row in rows]==[1430,1431]
                and all(row['actual_offset']==row['position']%B for row in rows),
                'Actual BF16 local/global cache shape/offset/row mappings '+str(index))
            q=torch.zeros((1,32,1646,D),dtype=torch.bfloat16);k=torch.zeros((1,H,1646,D),dtype=torch.bfloat16);v=k.clone()
            for position in observer.POSITIONS:
                row=position-1216;q[0,:,position,:]=query[row];k[0,:,position,:]=key[row];v[0,:,position,:]=value[row]
            learner=observer.learner_inputs(torch,index,segment,temp,q,k,v)
            result=(q.transpose(1,2),None);observer.namespace['_learner_outputs'](torch,index,temp,learner,result)
            check(all(n['fields'][name]['sha256']==l['fields'][name]['sha256']
                for n,l in zip(rows,learner) for name in ('Q','KV_current','O')),
                'Native NHD vs original learner full1646 BHTD/returnedBTHD exact selected-row codec '+str(index))
            if index==20:
                item=rows[1]['fields']['KV_attended'];layout=rows[1]['attended_layout']
                positions=torch.arange(408,1432)
                expected=cache[table[0,positions//16].long(),:,positions%16,:].permute(1,0,2)
                check(item['shape']==[16,1024,512] and item['bytes']==16777216
                    and Path(item['path']).read_bytes()==observer.raw(torch,expected)
                    and layout['logical_positions']==[408,1432] and layout['logical_pages']==list(range(25,90))
                    and layout['first_page_offset']==8 and layout['last_page_offset']==7
                    and layout['actual_blocks']==table[0,25:90].tolist()
                    and layout['masked_future_or_physical_padding_values_copied']==0,
                    'Actual reversed65 physicalpages exact408..1431 defined keys; no future/padding')
                check(item['sha256']==learner[1]['fields']['KV_attended']['sha256'],
                    'Original full1646 learner exact408..1431 KV codec matches same native represented fixture')
                del expected,positions
            block,offset=divmod(int(slots[214]),B);cache[block,0,offset,0]+=1
            try:observer.native_inputs(torch,index,config,metadata,query,key,value,cache)
            except ValueError:pass
            else:raise AssertionError('Wrong live/cache row accepted')
            check(True,'Actual live K/V vs wrong physical cache values rejected '+str(index))
            del q,k,v,result,query,key,value,cache,rows,learner
    check(not torch.cuda.is_initialized(),'No CUDA initialization in actual Torch CPU layout probe')
    peak=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024
    check(peak<=2**30,'Actual peak CPU RSS≤1GiB')
    proof=dict(passed=True,checked_at_UTC=datetime.now(timezone.utc).isoformat(),CPU_affinity=[45],
        actual_seconds=time.monotonic()-start,peak_RSS_bytes=peak,checks=checks,CUDA_initialized=False,
        actual_model_or_native_RPC_executed=False,original_model_controls_reused_not_retested=True,
        authority_frontier_has_CPU_sentinel_not_real_AP=True,actual_GPU_or_authority_dispatch=False,
        reused_original_observer_registry_cleanup_proof=str(root.HERE/'baseline32k-large-grpo-past-row-stage-CPUproof-v1.json'),
        original_math_changed=False,numerical_qualified=False,training_quality_qualified=False,optimizer_steps=0,
        source_sha256={str(path.resolve()):root.sha(path) for path in root.source_paths()-{root.PROOF}})
    root.PROOF.write_text(root.prior.json.dumps(proof,indent=2)+'\n')
    print(root.prior.json.dumps(dict(passed=True,proof=root.ref(root.PROOF),seconds=proof['actual_seconds'],peak_RSS_bytes=peak)))
if __name__=='__main__':main()
