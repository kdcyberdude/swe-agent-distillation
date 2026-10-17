"""Full-tensor fingerprints at unchanged native FP8 calls during cold prefill."""
import hashlib
import json
from pathlib import Path

import torch
from vllm.model_executor.layers.quantization.utils import fp8_utils

from inference_qwen_native_snapshot_worker_v3 import NativeSnapshotWorker


def fingerprint(value):
    cpu=value.detach().cpu()
    raw=torch.empty(cpu.numel(),dtype=cpu.dtype,device='cpu').copy_(cpu.reshape(-1)).view(torch.uint8).numpy().tobytes()
    return dict(shape=list(cpu.shape),dtype=str(cpu.dtype),sha256=hashlib.sha256(raw).hexdigest())


class NativeFingerprintWorker(NativeSnapshotWorker):
    def load_model(self,*,load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        self.fingerprint_armed=False;self.fingerprints=[];self.native_weights={}
        for name,layer in self.get_model().named_modules():
            weight=getattr(layer,'weight',None);scale=getattr(layer,'weight_scale_inv',None)
            if weight is not None and scale is not None and weight.dtype==torch.float8_e4m3fn:
                self.native_weights[weight.data_ptr()]=dict(name=name,weight=weight,scale=scale)
        if not self.native_weights:raise ValueError('Missing native target FP8 bindings')
        self.native_fp8=fp8_utils.w8a8_triton_block_scaled_mm;fp8_utils.w8a8_triton_block_scaled_mm=self.native_mm

    def native_mm(self,a,w,sa,sb,block_size,output_dtype=torch.float16):
        output=self.native_fp8(a,w,sa,sb,block_size,output_dtype)
        state=self.native_weights.get(w.data_ptr())
        if self.fingerprint_armed and state is not None:
            if (a.ndim!=2 or a.shape[0] not in (1632,839) or block_size!=[128,128] or output_dtype!=torch.bfloat16 or
                    sa.shape!=(a.shape[0],a.shape[1]//128) or sa.dtype!=torch.float32 or sb.data_ptr()!=state['scale'].data_ptr()):
                raise ValueError('Require original real-token prefill FP8/scales contract')
            if a.is_cuda and torch.cuda.is_current_stream_capturing():raise ValueError('Full CPU fingerprints cannot run during graph capture')
            if len(self.fingerprints)>=3*len(self.native_weights):raise ValueError('Bounded three-chunk diagnostic only')
            self.fingerprints.append(dict(name=state['name'],order=len(self.fingerprints),
                tensors={name:fingerprint(value) for name,value in [('a',a),('a_scale',sa),('output',output)]}))
        return output

    def native_snapshot_arm(self):
        if self.fingerprints:raise ValueError('Preserve original fingerprints')
        self.fingerprint_armed=True
        return super().native_snapshot_arm()

    @torch.inference_mode()
    def native_snapshot_report(self,directory):
        self.fingerprint_armed=False;result=super().native_snapshot_report(directory)
        for name in (s['name'] for s in self.native_weights.values()):
            calls=[r for r in self.fingerprints if r['name']==name]
            if [r['tensors']['a']['shape'][0] for r in calls]!=[1632,1632,839]:raise ValueError('Missing all three full target projection calls')
        path=Path(directory)/('gpu-'+result['uuid'])/'report.json';report=json.loads(path.read_text());report.update(native_FP8_full_fingerprints=self.fingerprints,
            fingerprint_scope='Every full quantized input, original F32 scale tensor and native BF16 output for all target FP8 calls in the armed cold prefill. CPU SHA256 requires stream synchronization; no timing inference. Original native arithmetic delegates first and returns exact output object. Unarmed controls do not fingerprint; passive API identity/exact output gate required. Actual unquantized preprocessing and non-FP8 modules are not captured; first changed full projection is a boundary, not root cause.')
        path.write_text(json.dumps(report,indent=2)+'\n');return dict(**result,native_FP8_full_fingerprints=len(self.fingerprints))
