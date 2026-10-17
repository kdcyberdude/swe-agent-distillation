"""Native prefill + persistent model step + HOST greedy sampling/token loop.

This is not complete device-persistent autoregressive decoding. Import is CPU-only;
GPU resources/launches occur only after primary admission and explicit creation.
"""
class OutputRuntime:
    """Expose preallocated actual logits output through the real MPK binding API."""
    def __init__(self,runtime,logits_symbol,extra_outputs=None):
        self.runtime=runtime
        self.outputs={'logits_softcap':logits_symbol,**(extra_outputs or {})}
    def __getattr__(self,name):return getattr(self.runtime,name)
    def new_tensor(self,dims,**kwargs):
        name=kwargs.get('name')
        if name in self.outputs:
            symbol=self.outputs[name]
            if tuple(dims)!=tuple(symbol.shape) or symbol.dtype!=kwargs['dtype']:
                raise ValueError('original captured output shape/precision required')
            return symbol
        return self.runtime.new_tensor(dims,**kwargs)


class OnePassStep:
    def __init__(self,runtime,token,position,logits,export,stream,bridge,bundle,captures):
        import torch
        if runtime.mode!='onepass' or not runtime._is_compiled:
            raise ValueError('require actual compiled MPK ONEPASS runtime')
        if token.shape!=(1,) or position.shape!=(1,) or token.dtype!=torch.int64 or position.dtype!=torch.int64:
            raise ValueError('actual int64 token/position buffers required')
        if logits.shape!=(1,262144) or logits.dtype!=torch.bfloat16:
            raise ValueError('original BF16 output buffer required')
        if token.device!=position.device or token.device!=logits.device or token.device.type!='cuda':
            raise ValueError('single actual CUDA worker required')
        self.runtime=runtime;self.token=token;self.position=position;self.logits=logits
        self.export=export;self.stream=stream;self.expected_position=export['prompt_length']
        self.closed=False;self.bridge=bridge;self.bundle=bundle;self.traced=False
        self.captures=captures
        suppressed=export['suppressed_token_ids']
        if any(type(value)is not int or not 0<=value<262144 for value in suppressed):
            raise ValueError('Original model suppression token IDs required')
        with torch.cuda.stream(stream):
            self.suppressed=torch.tensor(suppressed,dtype=torch.int64,device=token.device)
        with torch.cuda.stream(stream):bridge.wait_ready(stream)

    def __call__(self,token,position):
        import torch
        if self.closed or position!=self.expected_position or not 0<=token<262144 or position>=32768:
            raise ValueError('stale, rewound or invalid decode step')
        with torch.cuda.stream(self.stream):
            self.token.fill_(int(token));self.position.fill_(int(position))
            def execute(actual_token,actual_position,position_tensor,actual_stream):
                if actual_token!=token or actual_position!=position or position_tensor is not self.position:
                    raise ValueError('bridge request/token/position contract changed')
                if actual_stream is not self.bundle.stream:raise ValueError('actual caller stream changed')
                # Reset device counters on EVERY model step to avoid profiler
                # capacity overflow. Export only the first full-model step.
                self.bundle.prepare_trace(self.bundle.spec['trace_name']+'_position'+str(position))
                self.bundle.run_onepass()
                self.traced=True
                return self.logits
            self.bridge.decode_step(token,self.position,execute)
            self.stream.synchronize()
            if not hasattr(self,'first_step_logits'):
                from pathlib import Path
                self.first_step_logits=self.logits.detach().to('cpu',copy=True)
                torch.save(self.first_step_logits,Path(self.bundle.spec['output_dir'])/'first_step_logits.pt')
                retained={}
                for layer,case in self.captures.items():
                    start=0 if case['window']==0 else max(0,position-case['window']+1)
                    retained[layer]={key:case[key] for key in ('owner','head_dim','window','native_contract')}
                    retained[layer].update(position=position,valid_start=start,valid_stop=position+1,
                        query=case['query'].reshape(8,case['head_dim']).detach().to('cpu',copy=True),
                        keys=case['keys'][start:position+1].detach().to('cpu',copy=True),
                        values=case['values'][start:position+1].detach().to('cpu',copy=True),
                        control_output=case['control_output'].detach().to('cpu',copy=True))
                if retained:torch.save(retained,Path(self.bundle.spec['output_dir'])/'actual_attention_inputs.pt')
            # Same original multimodal token suppression after BF16 softcap.
            self.logits.index_fill_(1,self.suppressed,-float('inf'))
            # Original greedy argmax; no RNG, precision cast or alternative logits.
            result=int(torch.argmax(self.logits,dim=-1).item())
        self.bridge.accept(result)
        self.expected_position+=1
        return result

    def close(self):
        if not self.closed:
            self.stream.synchronize()
            self.runtime.finalize()
            if self.bridge.state!='cancelled':self.bridge.cancel()
            self.closed=True
