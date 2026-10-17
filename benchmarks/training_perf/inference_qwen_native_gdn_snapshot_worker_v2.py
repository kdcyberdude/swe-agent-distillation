"""Passive full-input/state capture at Qwen layer36's existing native GDN op."""
import hashlib
import json
from pathlib import Path

import torch
from vllm.forward_context import get_forward_context

from inference_qwen_native_snapshot_worker_v3 import NativeSnapshotWorker


def clone(value):
    return value.detach().clone()


class NativeGDNSnapshotWorker(NativeSnapshotWorker):
    def load_model(self,*,load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        self.gdn_armed=False;self.gdn_captures=[];self.gdn_active=None
        targets=[m for name,m in self.get_model().named_modules() if name=='language_model.model.layers.36.linear_attn']
        if len(targets)!=(1 if self.parallel_config.rank==3 else 0):raise ValueError('Require original PP6 layer36 on rank3')
        for layer in targets:
            if not layer.enable_fused_gdn_decode:raise ValueError('Expected native packed GDN entry point')
            packed=layer._forward_core_fused_norm_packed;core=layer._forward_core
            def capture_packed(mixed_qkvz,ba,core_attn_out):
                if not self.gdn_armed:return packed(mixed_qkvz,ba,core_attn_out)
                metadata=get_forward_context().attn_metadata[layer.prefix]
                if (len(self.gdn_captures)>=3 or self.gdn_active is not None or mixed_qkvz.shape[0]>2048 or
                        metadata.num_actual_tokens!=mixed_qkvz.shape[0] or metadata.num_prefills!=1 or
                        metadata.num_decodes!=0 or metadata.spec_sequence_masks is not None):
                    raise ValueError('Require three bounded real-token single-request prefill chunks')
                if mixed_qkvz.is_cuda and torch.cuda.is_current_stream_capturing():raise ValueError('Do not capture GDN state inside CUDA graph')
                capture=dict(mixed_qkvz=clone(mixed_qkvz),ba=clone(ba))
                for name in ('has_initial_state','non_spec_query_start_loc','non_spec_state_indices_tensor','prefill_state_indices',
                        'prefill_has_initial_state','prefill_query_start_loc','chunk_indices','chunk_offsets'):
                    value=getattr(metadata,name)
                    if value is not None:capture['metadata_'+name]=clone(value)
                def states(label):
                    for name,index,cache in (('conv',metadata.non_spec_state_indices_tensor,layer.kv_cache[0]),
                            ('ssm',metadata.prefill_state_indices,layer.kv_cache[1])):
                        if index is None or index.ndim!=1 or index.numel()!=1:raise ValueError('Require one selected native state per prefill')
                        capture[label+'_'+name]=cache.index_select(0,index.long()).clone()
                states('before');self.gdn_active=capture
                try:output=packed(mixed_qkvz,ba,core_attn_out)
                finally:self.gdn_active=None
                if 'core_output' not in capture:raise ValueError('Native packed prefill bypassed expected core')
                capture['packed_output']=clone(core_attn_out);states('after');self.gdn_captures.append(capture)
                return output
            def capture_core(mixed_qkv,b,a,core_attn_out):
                capture=self.gdn_active
                if capture is not None:
                    capture.update(mixed_qkv=clone(mixed_qkv),b=clone(b),a=clone(a))
                output=core(mixed_qkv=mixed_qkv,b=b,a=a,core_attn_out=core_attn_out)
                if capture is not None:capture['core_output']=clone(core_attn_out)
                return output
            layer._forward_core_fused_norm_packed=capture_packed;layer._forward_core=capture_core

    def native_snapshot_arm(self):
        if self.gdn_captures:raise ValueError('Preserve existing GDN snapshots')
        self.gdn_armed=True
        return super().native_snapshot_arm()

    @torch.inference_mode()
    def native_snapshot_report(self,directory):
        self.gdn_armed=False;result=super().native_snapshot_report(directory);root=Path(directory)/('gpu-'+result['uuid']);rows=[]
        if len(self.gdn_captures)!=(3 if self.parallel_config.rank==3 else 0):raise ValueError('Missing actual layer36 prefill calls')
        for i,capture in enumerate(self.gdn_captures):
            tensors={k:v.cpu() for k,v in capture.items()};filename=f'gdn36_call{i:02d}.pt';torch.save(tensors,root/filename)
            rows.append(dict(call=i,file=filename,tensors={k:dict(shape=list(v.shape),dtype=str(v.dtype),
                sha256=hashlib.sha256(torch.empty(v.numel(),dtype=v.dtype).copy_(v.reshape(-1)).view(torch.uint8).numpy().tobytes()).hexdigest()) for k,v in tensors.items()}))
        path=root/'report.json';report=json.loads(path.read_text());report.update(native_GDN36=rows,
            gdn_scope='Full original packed qkvz/ba and unpacked qkv/b/a; selected conv/SSM before/after; metadata; core output before native gated norm and packed output after it. Copies only in the armed existing opaque native op; delegates original native methods and returns their exact objects. Passive API identity/within-engine output gate remains required. No speed/quality/root-cause claim.')
        path.write_text(json.dumps(report,indent=2)+'\n');return dict(**result,native_GDN36=len(rows))
