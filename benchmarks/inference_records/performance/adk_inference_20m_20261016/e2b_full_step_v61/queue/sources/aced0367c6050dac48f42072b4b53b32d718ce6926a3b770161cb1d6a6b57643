"""Retain V2 host-prepared metadata, then export completed native-prefill KV.

The original attention implementation and its CUDA graphs stay untouched.
Device copies occur only in the explicit same-process export RPC.
"""
import hashlib
import json
from pathlib import Path

from inference_e2b_native_state import E2BNativeStateProbe
from cache_binding import gather_plan,pack_native_cache

STATE_SHA='e6b46ff271a5469064fb595f4278cb06104b2756b7acba068abcd2e9da960cf2'
BACKEND='vllm.v1.attention.backends.triton_attn'


def validate_raw_state(path):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=STATE_SHA:raise ValueError('raw actual native metadata changed')
    state=json.loads(raw)
    rows={r['name']:r for r in state['tensors']}
    prefix='language_model.model.'
    for name in ('normalizer','embed_scale_per_layer','per_layer_input_scale','per_layer_projection_scale'):
        r=rows[prefix+name]
        if (r['kind'],r['dtype'],r['shape'])!=('buffer','torch.bfloat16',[]):
            raise ValueError('original actual BF16 scalar metadata required')
    for i in range(35):
        r=rows[prefix+f'layers.{i}.layer_scalar']
        if r['dtype']!='torch.bfloat16' or r['shape']!=[1]:raise ValueError('original layer scalar metadata')
    # This raw metadata is usable even though 1/9 reproduction outputs differed.
    # It is NOT an independent quality/reproduction pass.
    return rows


class E2BNativePrefillExport(E2BNativeStateProbe):
    def e2b_export_arm(self,prompt_tokens,state_path):
        import os
        if os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING')!='0':
            raise ValueError('export references require original same-process MP0 execution')
        identity=self.e2b_native_identity()
        if (identity['tensor_parallel'],identity['pipeline_parallel'],identity['dtype'],identity['context_length'],identity['seed'])!=(1,1,'torch.bfloat16',32768,42):
            raise ValueError('require original native E2B configuration')
        if identity['uuid']!='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67' or identity['data_parallel']!=1:
            raise ValueError('retain original physical GPU1 native control')
        if identity['quantization'] is not None or identity['enforce_eager']:
            raise ValueError('original compiled BF16 native prefill required')
        if not 0<len(prompt_tokens)<32768:raise ValueError('invalid public prompt')
        if identity['prefix_caching'] or identity['fast_prefill'] or identity['cache_dtype']!='auto':
            raise ValueError('original native APCoff/fastprefilloff/BF16 KVauto required')
        if (self.cache_config.gpu_memory_utilization,self.scheduler_config.max_num_seqs,self.scheduler_config.max_num_batched_tokens)!=(0.8,6,2048):
            raise ValueError('original native memory/scheduler configuration required')
        if getattr(self,'_mpk_prepare_owner',None) is not None:raise ValueError('native observer already armed')
        if not self.use_v2_model_runner:raise ValueError('Original V2 model runner required')
        self._mpk_raw_metadata=validate_raw_state(state_path)
        config_path=Path(self.model_config.model)/'config.json'
        if hashlib.sha256(config_path.read_bytes()).hexdigest()!='1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330':
            raise ValueError('original E2B checkpoint configuration changed')
        from decode_graph_v3 import graph
        produced=set();required=set()
        for task in graph(json.loads(config_path.read_text())).tasks:
            required.update(name for name in task.inputs if name not in produced)
            produced.add(task.output)
        self._mpk_required=required
        model=self.get_model()
        self._mpk_text=model.language_model.model
        self._mpk_prompt=tuple(int(x) for x in prompt_tokens)
        self._mpk_exports={};self._mpk_last_metadata=None
        for i in range(15):
            attn=self._mpk_text.layers[i].self_attn.attn
            if type(attn.impl).__module__!=BACKEND:
                raise ValueError('native Triton cache schema only; do not switch backend')
        owner=self.model_runner.model_state
        original=owner.prepare_attn
        def observe(*args,**kwargs):
            result=original(*args,**kwargs)
            self._mpk_last_metadata=result
            return result
        self._mpk_prepare_owner=owner
        self._mpk_prepare_original=original
        owner.prepare_attn=observe
        return {'armed':True,'identity':identity,'expected_prompt_length':len(prompt_tokens),
                'scope':'retain host-prepared metadata through native replay; cache copies occur only at export; no quality claim'}

    def e2b_export_take(self):
        # Same-process RPC returns actual tensor references; never serialize them
        # through an API, transfer process, disk weight export or replacement load.
        try:
            metadata=getattr(self,'_mpk_last_metadata',None)
            if not isinstance(metadata,dict) or not metadata:
                raise ValueError('No actual native host-prepared attention metadata')
            import torch
            torch.cuda.synchronize()
            for i in range(15):
                attn=self._mpk_text.layers[i].self_attn.attn
                row=metadata[attn.layer_name]
                seq=row.seq_lens.detach().to(device='cpu').tolist()
                q=row.query_start_loc.detach().to(device='cpu').tolist()
                if len(q)!=len(seq)+1 or q[0]!=0 or any(a>b for a,b in zip(q,q[1:])):
                    raise ValueError('Native query/sequence metadata differs')
                active=[j for j,n in enumerate(seq) if n==len(self._mpk_prompt) and q[j+1]>q[j]]
                if len(active)!=1:
                    raise ValueError('Unique completed native-prefill request required')
                table=row.block_table[active[0]].detach().to(device='cpu').tolist()
                cache=attn.kv_cache
                window=0 if i%5==4 else 512
                plan=gather_plan(table,tuple(cache.shape),len(self._mpk_prompt),window)
                self._mpk_exports[i]=pack_native_cache(cache,plan)
            if set(self._mpk_exports)!=set(range(15)):
                raise ValueError('incomplete native-prefill KV owner coverage')
            text=self._mpk_text
            symbols={}
            for name,tensor in list(text.named_parameters())+list(text.named_buffers()):
                if name not in self._mpk_required:continue
                expected=self._mpk_raw_metadata.get('language_model.model.'+name)
                if expected is None or (str(tensor.dtype),list(tensor.shape))!=(expected['dtype'],expected['shape']):
                    raise ValueError('loaded original tensor metadata changed')
                symbols[name]=tensor.view(1) if tensor.ndim==0 else tensor
            for kind,i in [('sliding_attention',0),('full_attention',4)]:
                symbols['rope.'+kind]=text.layers[i].self_attn.rotary_emb.cos_sin_cache[:32768]
            for i,cache in self._mpk_exports.items():symbols[f'cache.{i}']=cache
            return {'symbols':symbols,'prompt_token_ids':self._mpk_prompt,
                    'prompt_length':len(self._mpk_prompt),'owner_ids':tuple(sorted(self._mpk_exports)),
                    'raw_metadata_sha256':STATE_SHA,
                    'scope':'actual original weight/buffer references and gathered native-prefill KV; no arithmetic or quality qualification'}
        finally:
            owner=getattr(self,'_mpk_prepare_owner',None)
            if owner is not None:owner.prepare_attn=self._mpk_prepare_original
            self._mpk_prepare_owner=None
            self._mpk_last_metadata=None
