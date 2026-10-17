"""Explicitly armed, read-only native B1 operation capture; no inference on import.

Primary integrates this extension into an admitted original native control before
its first decode. Captured inputs are actual original activations, never random
or reference/verifier data. No dispatch or model arithmetic is replaced.
"""
from native_export import E2BNativePrefillExport
from pairing import install_pair

class E2BNumericalCapture(E2BNativePrefillExport):
    def e2b_numerical_arm(self):
        if getattr(self,'_mpk_screen_handles',None):raise ValueError('numerical capture already armed')
        model=self.get_model();modules=dict(model.named_modules())
        self._mpk_screen_rows={};self._mpk_screen_handles=[]
        def ready():
            import torch
            if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
                raise RuntimeError('passive numerical capture requires real execution outside compilation/CUDA capture; compiled policy remains unchanged')
        def clone(value):return value.detach().clone()
        def event():
            import torch
            result=torch.cuda.Event();result.record(torch.cuda.current_stream());return result
        def install(name,kind):
            module=modules[name];pending={}
            def pre(_module,args):
                if name in self._mpk_screen_rows:return
                if kind=='rope':
                    positions,q,k=args
                    if q.shape[0]!=1:return
                    ready()
                    pending.update(positions=positions.detach().clone(),q=q.detach().clone(),k=None if k is None else k.detach().clone())
                else:
                    x=args[0]
                    if x.ndim!=2 or x.shape[0]!=1:return
                    ready()
                    pending['x']=x.detach().clone()
            def post(_module,args,out):
                if not pending or name in self._mpk_screen_rows:return
                ready()
                row=dict(pending);pending.clear()
                row.update(kind=kind,module=name,dispatch=getattr(getattr(module,'_forward_method',module.forward),'__qualname__',None))
                if kind=='rope':
                    row.update(q_out=out[0].detach().clone(),k_out=None if out[1] is None else out[1].detach().clone(),cos_sin=module.cos_sin_cache)
                else:
                    y=out[0] if isinstance(out,tuple) else out
                    row['native']=y.detach().clone()
                    if kind in ('norm','linear'):row['weight']=module.weight
                    if kind=='linear':
                        row['quant_method']=type(module.quant_method).__qualname__
                        if row['quant_method']!='UnquantizedLinearMethod':raise ValueError('original E2B unquantized projection required')
                import torch
                event=torch.cuda.Event();event.record(torch.cuda.current_stream())
                row['producer_event']=event
                self._mpk_screen_rows[name]=row
            self._mpk_screen_handles.extend([module.register_forward_pre_hook(pre),module.register_forward_hook(post)])
        for layer in (0,15):
            prefix=f'language_model.model.layers.{layer}'
            install(prefix+'.pre_feedforward_layernorm','norm')
            install(prefix+'.mlp.gate_up_proj','linear')
            mlp=modules[prefix+'.mlp']
            install_pair(mlp,prefix+'.mlp.act_fn',self._mpk_screen_rows,self._mpk_screen_handles,clone,ready,event)
        for layer in (0,4):install(f'language_model.model.layers.{layer}.self_attn.rotary_emb','rope')
        return {'armed':True,'requires':'original native control must include at least one B1 decode step','expected_records':8}

    def e2b_numerical_take(self):
        try:
            rows=getattr(self,'_mpk_screen_rows',{})
            if len(rows)!=8:raise ValueError(f'incomplete actual native B1 capture: {len(rows)}/8')
            return rows
        finally:
            for handle in getattr(self,'_mpk_screen_handles',[]):handle.remove()
            self._mpk_screen_handles=[]
