"""CPU45-only real geometry/registry proof; no model or CUDA execution."""
import ast
import copy
import inspect
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time
from types import SimpleNamespace as S

root = __import__('baseline32k-large-grpo-depth-sweep-root-v1')
observer = __import__('baseline32k-large-grpo-depth-sweep-observer-v1')
old_proof = __import__('baseline32k-large-grpo-cycle-cost-screen-CPUproof-v13')


def main():
    root.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {45},
        'CPU45/no visible GPUs; this authoring helper must not execute the proof')
    signal.alarm(60)
    start = time.monotonic()
    checks = []
    def check(value, label):
        root.require(value, label)
        checks.append(label)
    floor = 3*2**30 + 128*2**20 + 8*2**30
    root.require_native_disk(floor)
    try:
        root.require_native_disk(floor-1)
    except ValueError:
        pass
    else:
        raise AssertionError('Insufficient native cache/output/headroom accepted')
    check(root.native_namespace['runtime'] is root.native
        and root.native_namespace['controller'] is root.controller
        and root.native_namespace['write'] is root.write
        and root.learner_namespace['write'] is root.write
        and root.learner_namespace['__import__']('baseline32k-large-grpo-cycle-cost-screen-worker-v1') is root.worker,
        'Actual private native/learner production routes and corrected descriptor writer')
    expected_native = root.prior.changed(root.prior.original_admit_native.__code__, root.native_strings, {})
    expected_learner = root.prior.changed(root.learner_prior.original_admit.__code__, {
        'learner-root-review-v2.json':'learner-root-review-v1.json',
        'learner-manifest-v2.json':'learner-manifest-v1.json'}, {})
    check(root.original_admit_native.__code__ == expected_native
        and root.original_admit_learner.__code__ == expected_learner,
        'Whole original production code preserved except exact owned receipt leaf names')
    for name in ('admission','queue_sources','rank_leases'):
        function = getattr(root.worker, name)
        check(function.__globals__ is root.worker.capacity_namespace
            and function.__globals__['AP'] == root.worker.AP
            and function.__globals__['PREP'] == root.worker.PREP
            and function.__globals__['ENTRY'] == root.worker.ENTRY,
            'Actual capacity helper and new worker namespace '+name)
    check(root.learner_controller.main.__globals__['WORKER'] == root.worker.ENTRY
        and root.worker.load is root.worker.prior.load
        and root.native.engine_options() == root.native.prior.engine_options(),
        'Original loader/native options and public controller child route')
    import torch
    torch.set_num_threads(1)
    check(not torch.cuda.is_initialized(), 'Real CPU tensors only; no CUDA initialized')

    # Reuse the actual original q-pass/reject and factory9/v8 registry proof.
    # Only its operand-geometry facade grows to sixty layers; no Q guard changes.
    source = inspect.getsource(old_proof.main)
    changes = [
        ("prep['operation']=worker.operation()", "prep['operation']=worker.operation();prep['timeout_seconds']=90;prep['cost'].update(worker_seconds=70,controller_seconds=80,queue_seconds=90,diagnostic_output_reserve_bytes=128*2**20)"),
        ("worker.require(q is query and k is key and v is value and window==1024,'Actual resident binder receives same represented operand objects')",
         "worker.require((q,k,v)==operands[window],'Actual resident binder receives same represented operand objects')"),
        ("events.append('actual_resident_centered_forward_CPU_core_facade');return q",
         "events.append('actual_resident_centered_forward_CPU_core_facade');return q.transpose(1,2)"),
        ("    represented=worker.tensor_bytes(torch,torch.cat((key[0,:,1609,:],value[0,:,1609,:]),dim=-1))",
         "    represented=worker.tensor_bytes(torch,torch.cat((key[0,:,1609,:],value[0,:,1609,:]),dim=-1))\n"
         "    global_query=torch.zeros((1,32,1646,512),dtype=torch.bfloat16)\n"
         "    global_key=torch.zeros((1,4,1646,512),dtype=torch.bfloat16);global_value=torch.zeros_like(global_key)\n"
         "    global_key[0,:,:1610,:]=torch.arange(4*1610*512,dtype=torch.int64).remainder(251).to(torch.bfloat16).reshape(4,1610,512);global_value=-global_key\n"
         "    operands={1024:(query,key,value),None:(global_query,global_key,global_value)}"),
        ("        layer_idx=0;sliding_window=1024;is_causal=True;num_key_value_groups=2",
         "        is_causal=True\n"
         "        def __init__(self,index):\n"
         "            super().__init__();self.layer_idx=index;self.head_dim=512 if index%6==5 else 256;self.sliding_window=None if index%6==5 else 1024;self.num_key_value_groups=8 if index%6==5 else 2"),
        ("            answer=interfaces.get_interface(attention.NAME,None)(self,query,key,value,attention.TrainingMask(1646,1024),scaling=1.)",
         "            q,k,v=operands[self.sliding_window]\n"
         "            answer=interfaces.get_interface(attention.NAME,None)(self,q,k,v,attention.TrainingMask(1646,self.sliding_window),scaling=1.)"),
        ("answer[0].data_ptr()==query.data_ptr()", "answer[0].data_ptr()==q.data_ptr()"),
        ("torch.nn.ModuleList([Layer()])", "torch.nn.ModuleList([Layer(i) for i in range(60)])"),
        ("        def forward(self,ids):return self.text_model.layers[0](self.text_model.embed_tokens(ids))",
         "        def forward(self,ids):\n"
         "            hidden=self.text_model.embed_tokens(ids)\n"
         "            for layer in self.text_model.layers:hidden=layer(hidden)\n"
         "            return hidden"),
        ("calls['forward']=={'local':1,'global':0}", "calls['forward']=={'local':50,'global':10}"),
        ("'actual_resident_centered_forward_CPU_core_facade','local_observer_restored_before_original_exit',",
         "*(['actual_resident_centered_forward_CPU_core_facade']*60),'local_observer_restored_before_original_exit',"),
        ("                witness=worker.read(path.with_name('rank1.learner-layer0-KV-witness.json'))",
         "                _check_depth(torch,path.parent);witness=worker.read(path.with_name('rank1.learner-layer0-KV-witness.json'))"),
        ("worker.write(worker.HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v13.json',proof)", "_captured.append(proof)"),
        ("print(worker.prior.prior.prior.prior.json.dumps(dict(passed=True,seconds=proof['actual_seconds'])))", "pass  # captured proof; no inherited publication")]
    revised = source
    for before, after in changes:
        check(revised.count(before) == 1, 'One exact inherited registry-proof seam '+before[:65])
        revised = revised.replace(before, after, 1)
    inverse = revised
    for before, after in reversed(changes):
        inverse = inverse.replace(after, before, 1)
    check(inverse == source, 'Complete inverse; original registration/context/Q/MIN/cleanup protocol preserved')
    def check_depth(torch, path):
        closure = root.read(path/'rank1.learner-depth-sweep.json')
        check(closure['original_backend_restored'] and not closure['unknown']
            and closure['delegations'] == 60 and [x['index'] for x in closure['rows']] == list(range(60)),
            'All60 actual learner-binding rows and exact delegation restored on original Q pass/reject: '
            +str({k:closure[k] for k in ('original_backend_restored','unknown','delegations')})
            +' indexes='+str([x['index'] for x in closure['rows']]))
        for row in closure['rows']:
            shape = observer.geometry(row['index'])
            fields = row['fields']
            check(set(fields) == ({'Q','KV_current','O','KV_attended'} if row['index']==5 else {'Q','KV_current','O'})
                and fields['Q']['shape'] == [32,shape['D']]
                and fields['KV_current']['shape'] == [shape['KV'],2*shape['D']]
                and fields['O']['sha256'] == fields['Q']['sha256'],
                'Complete learner current mathematical fields '+str(row['index']))
        field = closure['rows'][5]['fields']['KV_attended']
        check(field['shape'] == [4,1610,1024] and field['bytes'] == 4*1610*1024*2,
            'First global1610 attended positions, no future/padding values')
    captured = []
    namespace = dict(vars(old_proof), worker=root.worker, controller=root.learner_controller,
        root=S(prior=root.prior,__file__=root.__file__), _captured=captured, _check_depth=check_depth)
    exec(compile(ast.parse(revised),__file__+':actual_v8_original_protocol','exec'),namespace)
    namespace['main']()
    check(len(captured)==1 and len(captured[0]['original_resident_context_order_and_cleanup_paths'])==2,
        'Original q-pass/reject controls actually exercised, no fabricated runtime qualification')

    # Two real CPU cache geometries reused across60 private implementation instances.
    # Mod251 BF16-exact values distinguish physical page/offset permutations.
    caches = {D:torch.arange(101*16*KV*2*D,dtype=torch.int64).remainder(251).to(torch.bfloat16)
        .reshape(101,16,KV,2*D).transpose(1,2) for D,KV in ((256,16),(512,4))}
    blocks = torch.arange(100,-1,-1,dtype=torch.int32).reshape(1,101)
    metadata = S(max_seq_len=1610,num_actual_tokens=394,use_cascade=False,causal=True,
        seq_lens=torch.tensor([1610]),query_start_loc=torch.tensor([0,394]),block_table=blocks,
        slot_mapping=torch.full((400,),-1,dtype=torch.long))
    metadata.slot_mapping[393] = int(blocks[0,100])*16+9
    operands = {}
    for D,KV in ((256,16),(512,4)):
        q = torch.ones((400,32,D),dtype=torch.bfloat16)
        k = torch.zeros((400,KV,D),dtype=torch.bfloat16);v=torch.zeros_like(k)
        k[393] = caches[D][int(blocks[0,100]),:,9,:D]
        v[393] = caches[D][int(blocks[0,100]),:,9,D:]
        operands[D] = (q,k,v,torch.empty_like(q))
    calls = []
    class Impl:
        scale=1.;logits_soft_cap=0.
        def __init__(self,index):
            shape=observer.geometry(index);self.index=index;self.head_size=shape['D'];self.num_heads=32
            self.num_kv_heads=shape['KV'];self.sliding_window=(1023,0) if shape['window'] else (-1,-1)
        def forward(self,layer,q,k,v,cache,meta,output,output_scale=None,output_block_scale=None):
            calls.append(self.index);output.copy_(q);return output
    layers=[]
    for index in range(60):
        shape=observer.geometry(index);impl=Impl(index)
        attention=S(impl=impl,head_size=shape['D'],head_size_v=shape['D'],kv_cache=caches[shape['D']],
            kv_sharing_target_layer_name=None,kv_cache_dtype='auto',attn_backend=S(get_name=lambda:'TRITON_ATTN'),
            _k_scale=torch.tensor(1.),_v_scale=torch.tensor(1.))
        layers.append(S(self_attn=S(attn=attention)))
    runner=S(model=S(language_model=S(model=S(layers=layers))))
    class CPU:
        cuda=S(is_current_stream_capturing=lambda:False)
        def __getattr__(self,name):return getattr(torch,name)
    cpu=CPU()
    for unavailable in (False, True):
        calls.clear();cpu.cuda=S(is_current_stream_capturing=lambda:unavailable)
        with tempfile.TemporaryDirectory(prefix='depth-native-CPU-') as temp,torch.no_grad():
            observer.install_native(cpu,runner,dict(output=temp))
            try:
                for index,layer in enumerate(layers):
                    a=layer.self_attn.attn;q,k,v,out=operands[observer.geometry(index)['D']]
                    check(a.impl.forward(a,q,k,v,a.kv_cache,metadata,out) is out,
                        'Exactly delegated original native output identity '+str(index))
            finally:
                closure=observer.uninstall_native(runner,temp)
            check(calls==list(range(60)) and closure['delegations']==60
                and closure['original_methods_restored'] and all('forward' not in vars(x.self_attn.attn.impl) for x in layers),
                'All60 delegates once and removes every owned instance wrapper')
            if unavailable:
                check(len(closure['unknown'])==60 and not closure['rows'], 'Graph-capture guard explicit unknown, native work preserved')
            else:
                check(not closure['unknown'] and [x['index'] for x in closure['rows']]==list(range(60)), 'All60 native rows complete')
                row=closure['rows'][5];field=row['fields']['KV_attended']
                expected=caches[512][blocks[0,torch.arange(1610)//16].long(),:,torch.arange(1610)%16,:].permute(1,0,2)
                check(Path(field['path']).read_bytes()==observer.raw(torch,expected)
                    and row['attended_layout']['actual_blocks']==list(range(100,-1,-1))
                    and row['padded_query_rows']==6 and field['shape']==[4,1610,1024],
                    'Exact reversed101 physical pages, current1609 and only defined global1610 keys')
    layers[7].self_attn.attn.impl.head_size=255
    try:
        observer.install_native(cpu,runner,dict(output='UNUSED_CPU_ONLY'))
    except ValueError:
        check(all('forward' not in vars(x.self_attn.attn.impl) for x in layers)
            and not hasattr(runner,'_depth_sweep_owned'), 'Partial-install failure restores all preceding native wrappers')
    else:
        raise AssertionError('Invalid layer7 implementation geometry accepted')
    layers[7].self_attn.attn.impl.head_size=256
    with tempfile.TemporaryDirectory(prefix='depth-write-CPU-') as temp:
        path=Path(temp)/'not-authority.json';descriptor=root.write(path,{'CPU_only':True})
        check(descriptor==root.ref(path), 'Actual writer returns hash descriptor after completed publication')
    from vllm.v1.serial_utils import MsgpackEncoder,MsgpackDecoder
    original_flag=os.environ.get('VLLM_ALLOW_INSECURE_SERIALIZATION')
    os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']='1'
    try:
        for callback in (root.native.install,root.native.uninstall):
            check(MsgpackDecoder().decode(MsgpackEncoder().encode((callback,)))[0] is callback,
                'Actual native local RPC codec preserves callback identity '+callback.__name__)
    finally:
        if original_flag is None:os.environ.pop('VLLM_ALLOW_INSECURE_SERIALIZATION',None)
        else:os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']=original_flag
    check(not torch.cuda.is_initialized() and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=2*2**30,
        'CPU≤2GiB/no CUDA after actual geometry and registry paths')
    proof=dict(passed=True,checked_at_UTC=root.native.utc(),actual_seconds=time.monotonic()-start,
        CPU_affinity=[45],CUDA_initialized=False,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        checks=checks,native_and_learner_tensors_are_CPU_geometry_facades=True,
        actual_model_q_or_GPU_numerics_checked=False,original_qpass_qreject_v8_protocol=captured,
        all60_actual_observer_callbacks_CPU_exercised=True,global101_pages_1610_positions_CPU_checked=True,
        original_controller_or_authority_dispatch_executed=False,actual_native_RPC_codec_checked=True,
        no_new_authority_or_GPU=True,original_math_changed=False,backward_steps=0,optimizer_steps=0,
        numerical_qualified=False,training_quality_qualified=False,
        source_sha256={str(path):root.sha(path) for path in root.prior.import_closure(__file__)})
    root.write(root.PROOF,proof)
    print(root.prior.json.dumps(dict(passed=True,proof=root.ref(root.PROOF),seconds=proof['actual_seconds'])))


if __name__=='__main__':
    main()
