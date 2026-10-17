"""Passive per-MLP observer. Unique projections, never shared activation hooks."""
def install_pair(mlp,name,rows,handles,clone,ready,event):
    pending={}
    def gate_post(module,args,out):
        if name in rows:return
        value=out[0] if isinstance(out,tuple) else out
        if value.ndim!=2 or value.shape[0]!=1:return
        ready()
        if pending:raise ValueError('overlapping per-layer MLP capture')
        pending.update(x=clone(value),source=value,shape=tuple(value.shape))
    def down_pre(module,args):
        if name in rows or not pending:return
        ready();value=args[0]
        if value.ndim!=2 or tuple(value.shape)!=(1,pending['shape'][1]//2):
            raise ValueError('native gate/GELU/down-projection shape chain differs')
        activation=mlp.act_fn
        dispatch=getattr(getattr(activation,'_forward_method',activation.forward),'__qualname__',None)
        if not dispatch or dispatch.rsplit('.',1)[-1] not in ('forward_native','forward_cuda'):
            raise ValueError('unknown selected native GeluAndMul dispatch')
        rows[name]={'kind':'gelu_mul','module':name,'dispatch':dispatch,
                    'x':pending['x'],'native':clone(value),'producer_event':event(),
                    'capture_contract':'unique gate_up_proj output -> same-MLP down_proj input',
                    'gate_module':name.rsplit('.',1)[0]+'.gate_up_proj',
                    'down_module':name.rsplit('.',1)[0]+'.down_proj'}
        pending.clear()
    handles.extend([mlp.gate_up_proj.register_forward_hook(gate_post),mlp.down_proj.register_forward_pre_hook(down_pre)])
