"""Same passive60-row observer, with actual local21/25 attended KV windows."""
import ast
previous=__import__('baseline32k-large-grpo-depth-sweep-observer-v2')
source=previous.revised
changes=[
    ("                        row['attended_layout']=layout\n                    state['rows'][index]=row",
     "                        row['attended_layout']=layout\n"
     "                    elif index in (21,25):\n"
     "                        combined,layout=shared.cache_window(torch,kv_cache,metadata,256)\n"
     "                        require(raw(torch,combined[:,-1,:])==raw(torch,current),'Actual localwindow last row equals currentKV')\n"
     "                        fields['KV_attended']=retain(torch,config['output'],f'native-layer{index}-KV-attended',combined,[16,1024,512])\n"
     "                        row['attended_layout']=dict(layout,masked_future_or_physical_padding_values_copied=0)\n"
     "                    state['rows'][index]=row"),
    ("                row['attended_layout']=dict(logical_positions=[0,1610],math_D=512,KV_heads=4,\n                    attended_positions=1610,masked_future_or_physical_padding_values_copied=0)\n            state['rows'][index]=row",
     "                row['attended_layout']=dict(logical_positions=[0,1610],math_D=512,KV_heads=4,\n                    attended_positions=1610,masked_future_or_physical_padding_values_copied=0)\n"
     "            elif index in (21,25):\n"
     "                combined=torch.cat((key[0,:,586:1610,:],value[0,:,586:1610,:]),dim=-1)\n"
     "                require(raw(torch,combined[:,-1,:])==raw(torch,current),'Same original localwindow last row/currentKV')\n"
     "                fields['KV_attended']=retain(torch,output,f'learner-depth-layer{index}-KV-attended',combined,[16,1024,512])\n"
     "                row['attended_layout']=dict(logical_positions=[586,1610],math_D=256,KV_heads=16,\n"
     "                    attended_positions=1024,masked_future_or_physical_padding_values_copied=0)\n"
     "            state['rows'][index]=row")]
revised=source
for before,after in changes:
    previous.require(revised.count(before)==1,'Exactly one new defined-window observation seam')
    revised=revised.replace(before,after,1)
inverse=revised
for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
previous.require(inverse==source,'Whole observer inverse; original60 callbacks/delegates/returns/math unchanged')
namespace=dict(__file__=__file__,__name__='private_depth_window_observer')
exec(compile(ast.parse(revised),__file__+':two_local_windows','exec'),namespace)
globals().update({name:value for name,value in namespace.items() if not name.startswith('__')})
