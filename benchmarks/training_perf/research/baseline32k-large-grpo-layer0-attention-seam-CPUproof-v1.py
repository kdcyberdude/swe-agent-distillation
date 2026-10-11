"""CPU-only live-interface/layout and original registry/context proof."""
import ast
import copy
import inspect
import os
from pathlib import Path
import resource
import signal
import tempfile
import time
from types import SimpleNamespace as S
root=__import__('baseline32k-large-grpo-layer0-attention-seam-root-v1')
observer=__import__('baseline32k-large-grpo-layer0-attention-seam-observer-v1')
old_proof=__import__('baseline32k-large-grpo-cycle-cost-screen-CPUproof-v13')
def main():
    root.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45 only/no visible GPUs')
    signal.alarm(60);start=time.monotonic()
    floor=3*2**30+64*2**20+8*2**30
    root.require_native_disk(floor)
    try:root.require_native_disk(floor-1)
    except ValueError:pass
    else:raise AssertionError('Insufficient native cache/output/headroom accepted')
    import torch
    torch.set_num_threads(1);root.require(not torch.cuda.is_initialized(),'CPU tensors only')
    source=inspect.getsource(old_proof.main)
    changes=[
        ("prep['operation']=worker.operation()","prep['operation']=worker.operation();prep['timeout_seconds']=90;prep['cost'].update(worker_seconds=70,controller_seconds=80,queue_seconds=90)"),
        ("events.append('actual_resident_centered_forward_CPU_core_facade');return q","events.append('actual_resident_centered_forward_CPU_core_facade');return q.transpose(1,2)"),
        ('layer_idx=0;sliding_window=1024;','layer_idx=0;head_dim=256;sliding_window=1024;'),
        ("worker.write(worker.HERE/'baseline32k-large-grpo-cycle-cost-screen-CPUproof-v13.json',proof)","_captured.append(proof)"),
        ("print(worker.prior.prior.prior.prior.json.dumps(dict(passed=True,seconds=proof['actual_seconds'])))","_learner_seam_checked(Path(temp) if False else paths)")]
    revised=source
    for before,after in changes:
        root.require(revised.count(before)==1,'Exact existing actual registry proof seam '+before)
        revised=revised.replace(before,after)
    inverse=revised
    for before,after in reversed(changes):inverse=inverse.replace(after,before)
    root.require(inverse==source,'Complete proof inverse; real v8 registry/binder/gates retained')
    captured=[]
    namespace=dict(vars(old_proof),worker=root.worker,controller=root.learner_controller,
        root=S(prior=root.learner_root.prior,__file__=root.__file__),_captured=captured,
        _learner_seam_checked=lambda paths:None)
    # Check the new capture before each original proof temp directory is removed.
    before="witness=worker.read(path.with_name('rank1.learner-layer0-KV-witness.json'))"
    after="_check_learner_seam(torch,path.parent);"+before
    root.require(revised.count(before)==1,'One retained observer witness check')
    revised=revised.replace(before,after)
    def check_learner(torch,path):
        seam=root.read(path/'rank1.learner-layer0-attention-seam.json')
        root.require(seam['target_calls']==1 and len(seam['observations'])==1 and not seam['unknown']
            and seam['original_backend_restored'],'New learner seam complete/restored on original Q pass and reject')
        fields=seam['observations'][0]['fields']
        root.require(set(fields)=={'Q','KV','O'} and fields['KV']['bytes']==16*2**20
            and fields['Q']['sha256']==fields['O']['sha256'],'Same CPU delegated-output facade, exact1024 defined keys only')
    namespace['_check_learner_seam']=check_learner
    exec(compile(ast.parse(revised),__file__+':actual_registry_original_proof','exec'),namespace)
    namespace['main']()
    # Actual installed source confirms private live dispatch and output layout.
    site=root.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    attn_source=(site/'model_executor/layers/attention/attention.py').read_text()
    triton_source=(site/'v1/attention/backends/triton_attn.py').read_text()
    root.require('self.impl.forward(' in attn_source and 'output = output.view(-1, self.num_heads, self.head_size_v)' in attn_source
        and 'kv_cache = kv_cache.transpose(1, 2)' in triton_source and 'kv_cache.split(hs, dim=-1)' in triton_source,
        'Installed real live implementation route and B,H,N,K+V/output layout source')
    class Impl:
        head_size=256;num_heads=32;num_kv_heads=16;sliding_window=(1023,0);scale=1.;logits_soft_cap=0.
        def forward(self,layer,query,key,value,cache,metadata,output,output_scale=None,output_block_scale=None):
            events.append('original_native_once');output.copy_(query);return output
    cache=torch.arange(101*16*16*512,dtype=torch.float32).to(torch.bfloat16).reshape(101,16,16,512).transpose(1,2)
    blocks=torch.arange(100,-1,-1,dtype=torch.int32).reshape(1,101)
    slot=int(blocks[0,100])*16+9
    metadata=S(max_seq_len=1610,num_actual_tokens=394,use_cascade=False,causal=True,
        seq_lens=torch.tensor([1610]),query_start_loc=torch.tensor([0,394]),block_table=blocks,
        slot_mapping=torch.full((400,),-1,dtype=torch.long))
    metadata.slot_mapping[393]=slot
    query=torch.ones((400,32,256),dtype=torch.bfloat16)
    key=torch.zeros((400,16,256),dtype=torch.bfloat16);value=torch.zeros_like(key)
    key[393]=cache[int(blocks[0,100]),:,9,:256];value[393]=cache[int(blocks[0,100]),:,9,256:]
    output=torch.empty_like(query);events=[]
    class CPU:
        cuda=S(is_current_stream_capturing=lambda:False)
        def __getattr__(self,name):return getattr(torch,name)
    cpu=CPU();implementation=Impl()
    attention=S(impl=implementation,head_size=256,head_size_v=256,kv_cache=cache,
        attn_backend=S(get_name=lambda:'TRITON_ATTN'),_k_scale=torch.tensor(1.),_v_scale=torch.tensor(1.))
    runner=S(model=S(language_model=S(model=S(layers=[S(self_attn=S(attn=attention))]))))
    for unavailable in (False,True):
        events.clear();cpu.cuda=S(is_current_stream_capturing=lambda:unavailable)
        with tempfile.TemporaryDirectory(prefix='attention-seam-native-CPU-') as temp,torch.no_grad():
            original=implementation.forward;observer.install_native(cpu,runner,dict(output=temp))
            result=implementation.forward(attention,query,key,value,cache,metadata,output)
            closure=observer.uninstall_native(runner,temp)
            root.require(result is output and events==['original_native_once'] and closure['delegations']==1
                and closure['original_impl_method_restored'],'Capture success/unknown always delegates once and restores')
            if unavailable:
                root.require(closure['unknown'] and not closure['observations'],'Graph-capture guard remains explicit unknown')
            else:
                row=closure['observations'][0]
                root.require(not closure['unknown'] and set(row['fields'])=={'Q','KV','O'}
                    and row['layout']['actual_blocks']==list(range(64,-1,-1))
                    and row['layout']['logical_pages']==list(range(36,101))
                    and row['padded_query_rows']==6 and row['padded_query_or_output_values_copied']==0,
                    'All65 noncontiguous physical pages and only defined current row; six padding rows excluded')
                raw=Path(row['fields']['KV']['path']).read_bytes()
                expected=cache[blocks[0,torch.arange(586,1610)//16].long(),:,torch.arange(586,1610)%16,:].permute(1,0,2)
                root.require(raw==observer.raw(torch,expected),'Exact actual1024 ordered K/V values, no page-boundary loss')
    fixture=root.fixture()
    if root.native.FIXTURE.exists():root.require(root.read(root.native.FIXTURE)==fixture,'Same retained native fixture')
    else:root.write(root.native.FIXTURE,fixture)
    native_plan=copy.deepcopy(root.read(root.native.prior.PREP));native_plan.update(operation=root.native.operation(),
        controller=str(root.controller.ENTRY),fixture=str(root.native.FIXTURE),timeout_seconds=90)
    native_plan['source_sha256'].update({str(root.controller.ENTRY):root.sha(root.controller.ENTRY),
        str(Path(root.native.__file__).resolve()):root.sha(root.native.__file__),str(root.native.FIXTURE):root.sha(root.native.FIXTURE)})
    root.controller.validate(native_plan)
    from vllm.v1.serial_utils import MsgpackEncoder,MsgpackDecoder
    old=os.environ.get('VLLM_ALLOW_INSECURE_SERIALIZATION');os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']='1'
    try:
        for callback in (root.native.install,root.native.uninstall):
            root.require(MsgpackDecoder().decode(MsgpackEncoder().encode((callback,)))[0] is callback,'Actual local RPC callback codec identity')
    finally:
        if old is None:os.environ.pop('VLLM_ALLOW_INSECURE_SERIALIZATION',None)
        else:os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']=old
    root.require(root.native.engine_options()==root.native.prior.engine_options() and not torch.cuda.is_initialized(),
        'Original native options unchanged, no CUDA initialized')
    proof=dict(passed=True,checked_at_UTC=root.native.utc(),actual_seconds=time.monotonic()-start,
        CPU_affinity=[45],CUDA_initialized=False,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        native_and_learner_tensors_are_CPU_geometry_facades=True,actual_model_q_or_GPU_numerics_checked=False,
        installed_live_native_dispatch_source_checked=True,actual_native_local_RPC_codec=True,
        exact_native_disk_floor_bytes=floor,native_disk_scalar_pass_and_reject_checked=True,
        source_inverse_original_registry_proof=True,actual_learner_registry_and_resident_context_paths=captured,
        native_success_and_graph_capture_unknown_paths_delegate_once=True,native65_actual_pages_checked=True,
        mathematical_D256_physical_K256_V256_padding_exclusion=True,
        original_math_changed=False,backward_steps=0,optimizer_steps=0,numerical_qualified=False,training_quality_qualified=False,
        source_sha256={str(path):root.sha(path) for path in root.import_closure(__file__)})
    root.require(proof['peak_RSS_bytes']<=2*2**30,'Bounded≤2GiB CPU proof')
    root.write(root.PROOF,proof);print(root.json.dumps(dict(passed=True,proof=root.ref(root.PROOF),seconds=proof['actual_seconds'])))
if __name__=='__main__':main()
