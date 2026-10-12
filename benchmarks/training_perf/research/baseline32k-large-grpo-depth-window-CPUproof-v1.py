"""CPU45 actual observer/registry/controller routes; no model or GPU authority."""
import ast
import copy
from pathlib import Path
prior=__import__('baseline32k-large-grpo-depth-sweep-CPUproof-v2')
root=__import__('baseline32k-large-grpo-depth-window-root-v1')
observer=__import__('baseline32k-large-grpo-depth-window-observer-v1')
def route_check(torch):
    for name in ('install','uninstall','KV_run','host_run'):
        actual=getattr(root.native,name);before=getattr(root.native.depth_source,name)
        root.require(actual.__code__==before.__code__ and actual.__globals__ is vars(root.native)
            and actual.__globals__['observer'] is observer,'Whole actual native callback unchanged; newobserver only '+name)
    root.require(root.native.revised_run_source.replace(root.native.after,root.native.before,1)==root.native.original_run_source,
        'Whole original native closure/Q/sampler/head/cache source inverse')
    for name in ('validate','execute','main'):
        actual=getattr(root.controller,name);before=getattr(root.controller.depth_source,name)
        root.require(actual.__code__==before.__code__ and actual.__globals__['runtime'] is root.native,
            'Actual original90s controller/lease/execute routes '+name)
    root.require(root.worker.observed_parity.__code__==root.worker.depth_source.scoped_parity.__code__
        and root.worker.observed_parity.__globals__['observer'] is observer,
        'Same original learner scoped parity; observer binding changed alone')
    # Reuse exact installed unifier proof under its immutable depth2 namespace.
    # No new source or actual control predicates are substituted.
    prior.installed_hybrid_pages(torch)
def windows_check(torch,directory):
    value=root.read(directory/'rank1.learner-depth-sweep.json')
    for index in (21,25):
        row=value['rows'][index];field=row['fields']['KV_attended']
        root.require(field['shape']==[16,1024,512] and field['bytes']==16777216
            and row['attended_layout']['logical_positions']==[586,1610]
            and row['attended_layout']['masked_future_or_physical_padding_values_copied']==0,
            'Original full1646 learner retains exactly same1024 attended BF16positions at '+str(index))
        data=Path(field['path']).read_bytes()
        tensor=torch.frombuffer(bytearray(data),dtype=torch.bfloat16).reshape(16,1024,512)
        root.require(observer.raw(torch,tensor[:,-1,:])==Path(row['fields']['KV_current']['path']).read_bytes(),
            'Actual retained lastwindow row/currentKV exact metadata '+str(index))
    root.require(root.worker.current_reproduced(value,value),'Literal original60 control comparison pass')
    changed=copy.deepcopy(value);changed['rows'][25]['fields']['O']['sha256']='f'*64
    root.require(not root.worker.current_reproduced(changed,value),'One original currentfield mismatch retains failed calibration')
    try:root.worker.current_reproduced(dict(value,rows=value['rows'][:-1]),value)
    except ValueError:pass
    else:raise AssertionError('Truncated60 control comparison accepted')
    report=root.read(directory/'rank1.learner-depth-window-calibration.json')
    root.require(report['original_q_guard_changed'] is False and report['optimizer_steps']==0,
        'Window calibration retained before original q-pass/reject with nooptimizer')
def native_windows_check(torch,closure,caches,metadatas):
    positions=torch.arange(586,1610);metadata=metadatas[256]
    expected=caches[256][metadata.block_table[0,positions//16].long(),:,positions%16,:].permute(1,0,2)
    for index in (21,25):
        row=closure['rows'][index];field=row['fields']['KV_attended'];layout=row['attended_layout']
        root.require(field['shape']==[16,1024,512] and field['bytes']==16777216
            and Path(field['path']).read_bytes()==observer.raw(torch,expected)
            and layout['logical_positions']==[586,1610] and layout['logical_pages']==list(range(36,101))
            and layout['actual_blocks']==metadata.block_table[0,36:101].tolist()
            and layout['physical_tail_values_copied']==0,'Exactly all65 reversed physicalpages/586offset10/1609offset9 '+str(index))
        root.require(observer.raw(torch,expected[:,-1,:])==Path(row['fields']['KV_current']['path']).read_bytes(),
            'Actual already-written lastlocalwindow K/V equals livecurrent '+str(index))
changes=[
    ('root.origin.original_admit_native.__code__, root.native_strings','root.window_origin.original_admit_native.__code__, root.native_strings'),
    ('_installed_hybrid_pages(torch)','_route_check(torch)'),
    ("if row['index']==5 else", "if row['index'] in (5,21,25) else"),
    ("'First global1610 attended positions, no future/padding values')",
     "'First global1610 attended positions, no future/padding values');_windows_check(torch,path)"),
    ("row=closure['rows'][5];field=row['fields']['KV_attended']",
     "_native_windows_check(torch,closure,caches,metadatas);row=closure['rows'][5];field=row['fields']['KV_attended']"),
    ('global51_pages_32tokens_1610_positions_CPU_checked=True,actual_installed_page_unifier_CPU_checked=True',
     'global51_pages_32tokens_1610_positions_CPU_checked=True,actual_installed_page_unifier_CPU_checked=True,local21_25_full65_pages_1024_positions_CPU_checked=True,all60_original_control_comparison_pass_reject_CPU_checked=True')]
source=prior.revised;revised=source
for before,after in changes:
    root.require(revised.count(before)==1,'Exactly one inherited actual CPU protocol seam '+before[:85])
    revised=revised.replace(before,after,1)
inverse=revised
for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
root.require(inverse==source,'Whole CPU proof inverse; registry/Q/pass/reject/collectives/cleanup protocol unchanged')
if __name__=='__main__':
    namespace=dict(vars(prior.prior),__file__=__file__,root=root,observer=observer,
        _route_check=route_check,_windows_check=windows_check,_native_windows_check=native_windows_check)
    exec(compile(ast.parse(revised),__file__+':actual_two_local_windows','exec'),namespace)
    namespace['main']()
