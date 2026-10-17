"""Full CPU snapshots of every native target GDN prefill, with FP8 fingerprints."""
import hashlib
import json
from pathlib import Path

import torch
from vllm.forward_context import get_forward_context

from inference_qwen_native_fingerprint_worker import NativeFingerprintWorker


def copy_cpu(value):
    return value.detach().to(device='cpu',copy=True)


def wrap_gdn(worker,layer,name):
    packed=layer._forward_core_fused_norm_packed;core=layer._forward_core
    captures=[];worker.gdn_layers[name]=captures
    def capture_packed(mixed_qkvz,ba,core_attn_out):
        if not worker.gdn_armed:return packed(mixed_qkvz,ba,core_attn_out)
        metadata=get_forward_context().attn_metadata[layer.prefix]
        if (len(captures)>=3 or mixed_qkvz.shape[0]!=[1632,1632,839][len(captures)] or
                metadata.num_actual_tokens!=mixed_qkvz.shape[0] or metadata.num_prefills!=1 or
                metadata.num_decodes!=0 or metadata.spec_sequence_masks is not None):
            raise ValueError('Require three original real-token cold prefill chunks')
        if mixed_qkvz.is_cuda and torch.cuda.is_current_stream_capturing():raise ValueError('CPU snapshots cannot execute in graph capture')
        capture=dict(mixed_qkvz=copy_cpu(mixed_qkvz),ba=copy_cpu(ba));captures.append(capture)
        for key in ('has_initial_state','non_spec_query_start_loc','non_spec_state_indices_tensor','prefill_state_indices',
                'prefill_has_initial_state','prefill_query_start_loc','chunk_indices','chunk_offsets'):
            value=getattr(metadata,key)
            if value is not None:capture['metadata_'+key]=copy_cpu(value)
        def states(label):
            for key,index,cache in (('conv',metadata.non_spec_state_indices_tensor,layer.kv_cache[0]),
                    ('ssm',metadata.prefill_state_indices,layer.kv_cache[1])):
                if index is None or index.ndim!=1 or index.numel()!=1:raise ValueError('Require one selected prefill state')
                capture[label+'_'+key]=copy_cpu(cache.index_select(0,index.long()))
        states('before');output=packed(mixed_qkvz,ba,core_attn_out)
        if 'core_output' not in capture:raise ValueError('Native packed call bypassed core')
        capture['packed_output']=copy_cpu(core_attn_out);states('after');return output
    def capture_core(mixed_qkv,b,a,core_attn_out):
        output=core(mixed_qkv=mixed_qkv,b=b,a=a,core_attn_out=core_attn_out)
        if worker.gdn_armed:captures[-1]['core_output']=copy_cpu(core_attn_out)
        return output
    layer._forward_core_fused_norm_packed=capture_packed;layer._forward_core=capture_core


class NativeGDNAllWorker(NativeFingerprintWorker):
    def load_model(self,*,load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights);self.gdn_armed=False;self.gdn_layers={}
        for name,layer in self.get_model().named_modules():
            if name.startswith('language_model.model.layers.') and name.endswith('.linear_attn'):
                if not layer.enable_fused_gdn_decode:raise ValueError('Expected original packed GDN operation')
                wrap_gdn(self,layer,name)
        if len(self.gdn_layers)!=[8,8,8,9,8,7][self.parallel_config.rank]:raise ValueError('Unexpected original target GDN partition')

    def native_snapshot_arm(self):
        if any(self.gdn_layers.values()):raise ValueError('Preserve existing captures')
        self.gdn_armed=True;return super().native_snapshot_arm()

    @torch.inference_mode()
    def native_snapshot_report(self,directory):
        self.gdn_armed=False;result=super().native_snapshot_report(directory);root=Path(directory)/('gpu-'+result['uuid']);rows=[]
        for name,captures in self.gdn_layers.items():
            if len(captures)!=3:raise ValueError('Missing full native GDN calls')
            for i,tensors in enumerate(captures):
                filename=name.replace('.','_')+f'_call{i:02d}.pt';torch.save(tensors,root/filename)
                rows.append(dict(name=name,call=i,file=filename,tensors={k:dict(shape=list(v.shape),dtype=str(v.dtype),
                    sha256=hashlib.sha256(torch.empty(v.numel(),dtype=v.dtype,device='cpu').copy_(v.reshape(-1)).view(torch.uint8).numpy().tobytes()).hexdigest()) for k,v in tensors.items()}))
        path=root/'report.json';report=json.loads(path.read_text());report.update(native_GDN_full=rows,
            gdn_scope='Full original packed input qkvz/ba, selected conv/SSM before/after, actual metadata, core output before native gated norm and packed output after. All48target GDN blocks and all3coldprefill chunks; synchronous CPU copies, no extra retained GPU buffers. Original methods/output objects preserved. FP8 full fingerprints and passive API identity gate required. Not performance or quality evidence.')
        path.write_text(json.dumps(report,indent=2)+'\n');return dict(**result,native_GDN_full=len(rows))
