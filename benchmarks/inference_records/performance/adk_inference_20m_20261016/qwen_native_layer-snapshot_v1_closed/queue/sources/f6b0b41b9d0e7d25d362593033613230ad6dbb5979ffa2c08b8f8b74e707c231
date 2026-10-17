"""Unchanged native FP8 calls with device-side last-row snapshots."""
import hashlib
import json
from pathlib import Path

import torch
from vllm.model_executor.layers.quantization.utils import fp8_utils

from inference_qwen_native_snapshot_worker_v3 import NativeSnapshotWorker


class NativeLayerSnapshotWorker(NativeSnapshotWorker):
    def load_model(self,*,load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        self.native_layers={};self.native_sequence=torch.zeros(1,dtype=torch.int64,device=self.device)
        for name,layer in self.get_model().named_modules():
            weight=getattr(layer,'weight',None);scale=getattr(layer,'weight_scale_inv',None)
            if weight is None or scale is None or weight.dtype!=torch.float8_e4m3fn:continue
            if weight.data_ptr() in self.native_layers:continue
            n,k=weight.shape
            self.native_layers[weight.data_ptr()]=dict(name=name,weight=weight,scale=scale,
                a=torch.empty(k,dtype=weight.dtype,device=weight.device),a_scale=torch.empty(k//128,dtype=torch.float32,device=weight.device),
                output=torch.empty(n,dtype=torch.bfloat16,device=weight.device),
                hits=torch.zeros(1,dtype=torch.int64,device=weight.device),rows=torch.zeros(1,dtype=torch.int64,device=weight.device),
                order=torch.zeros(1,dtype=torch.int64,device=weight.device))
        if not self.native_layers:raise ValueError('Missing native target FP8 layers')
        self.native_fp8=fp8_utils.w8a8_triton_block_scaled_mm;fp8_utils.w8a8_triton_block_scaled_mm=self.native_mm

    def native_mm(self,a,w,sa,sb,block_size,output_dtype=torch.float16):
        output=self.native_fp8(a,w,sa,sb,block_size,output_dtype)
        state=self.native_layers.get(w.data_ptr())
        if state is not None:
            if (block_size!=[128,128] or output_dtype!=torch.bfloat16 or a.shape[1]!=state['a'].numel() or
                    sa.shape!=(a.shape[0],a.shape[1]//128) or sa.dtype!=torch.float32 or sb.data_ptr()!=state['scale'].data_ptr()):
                raise ValueError('Unsupported native FP8 snapshot shape/scale contract')
            # These copies are inside the existing opaque native FP8 call, so
            # CUDA graph replays retain them without changing its arithmetic.
            state['a'].copy_(a[-1]);state['a_scale'].copy_(sa[-1]);state['output'].copy_(output[-1])
            self.native_sequence.add_(1);state['order'].copy_(self.native_sequence);state['hits'].add_(1);state['rows'].fill_(a.shape[0])
        return output

    def native_snapshot_arm(self):
        for state in self.native_layers.values():state['hits'].zero_()
        self.native_sequence.zero_();torch.cuda.synchronize()
        return super().native_snapshot_arm()

    @torch.inference_mode()
    def native_snapshot_report(self,directory):
        result=super().native_snapshot_report(directory);root=Path(directory)/('gpu-'+result['uuid']);rows=[]
        torch.cuda.synchronize()
        for state in self.native_layers.values():
            if int(state['hits'].item())<=0:raise ValueError('A bound target FP8 layer did not execute after arming')
            tensors={name:state[name].cpu() for name in ('a','a_scale','output')};filename=state['name'].replace('.','_')+'.pt';torch.save(tensors,root/filename)
            rows.append(dict(name=state['name'],file=filename,shape=list(state['weight'].shape),
                last_rows=int(state['rows'].item()),calls=int(state['hits'].item()),last_order=int(state['order'].item()),
                tensor_sha256={name:hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for name,value in tensors.items()}))
        buffers={}
        for name,buffer in self.get_model().named_buffers():
            raw=buffer.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
            buffers[name]=dict(shape=list(buffer.shape),dtype=str(buffer.dtype),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        path=root/'report.json';report=json.loads(path.read_text());report.update(native_FP8_layers=rows,native_buffers=buffers,
            layer_scope='Actual last target FP8 row/scales/output after each unchanged native call. Device counters/order persist through CUDA graphs. Copies always run in control and captured phases. First-local attribution additionally requires API-selected head is last head call and matching layer row counts/order between engines.')
        path.write_text(json.dumps(report,indent=2)+'\n');return dict(**result,native_FP8_layers=len(rows))
