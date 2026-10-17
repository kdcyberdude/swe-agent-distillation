"""Actual resident function guard reproduction with stdlib protocol objects only.

No Torch/CUDA import or GPU inference is simulated; execution stops at lowerer
construction. This proves missing entry guards, not device numerical behavior.
"""
from contextlib import nullcontext
from pathlib import Path
import hashlib,json,runpy,sys
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
SOURCE=ROOT/'benchmarks/training_perf/mpk_staging/e2b/resident_decode_v11/model_decode.py'
class ReachedLowerer(Exception):pass
class TensorProtocol:
    def __init__(self,value,device):self.value=value;self.device=device;self.dtype='INT64';self.shape=(1,)
    def item(self):return self.value
    def __setitem__(self,key,value):pass

def reproduce():
    function=runpy.run_path(str(SOURCE))['decode'];device=SimpleNamespace(type='cuda',index=0)
    token=TensorProtocol(7,device);position=TensorProtocol(20000,device)
    stale_token=object();stale_position=object();seen={}
    runtime=SimpleNamespace(_is_compiled=False,mode='onepass',profiler_tensor=None,_model_tensors={'token':token,'position':position},gemma4_kv_store_layer=lambda:None,gemma4_attention_layer=lambda:None,attach_input=lambda tensor,name:object())
    class Lowerer:
        def __init__(self,wrapped,symbols,*args):
            seen.update(accepted_stale_token=symbols['token'] is stale_token,accepted_stale_position=symbols['position'] is stale_position)
            raise ReachedLowerer()
    torch=SimpleNamespace(int64='INT64',full=lambda *a,**kw:TensorProtocol(0,device),tensor=lambda *a,**kw:TensorProtocol(0,device),cuda=SimpleNamespace(stream=lambda s:nullcontext()))
    modules={'torch':torch,'mirage':SimpleNamespace(bfloat16='BF16',float32='FP32'),'decode_graph_v3':SimpleNamespace(graph=lambda c:None),'lowerer':SimpleNamespace(E2BLowerer=Lowerer),'onepass':SimpleNamespace(OutputRuntime=lambda *a:a)}
    # A CUDA1-labelled stream is accepted although tokens/position are CUDA0.
    stream=SimpleNamespace(device=SimpleNamespace(type='cuda',index=1))
    with patch.dict(sys.modules,modules):
        try:function(runtime,{'token':stale_token,'position':stale_position},object(),{'text_config':{'num_hidden_layers':35,'vocab_size':262144}},7,20000,512,stream,Path('/unused'))
        except ReachedLowerer:pass
        else:raise AssertionError('Expected stop before any lowerer/device work')
    assert seen==dict(accepted_stale_token=True,accepted_stale_position=True)
    assert 'torch' not in sys.modules
    return dict(CPU_only=True,Torch_imports=0,CUDA_imports=0,actual_original_function_reached_lowerer_with=seen,stream_device_mismatch_not_checked=True,scope='Entry-guard reproduction with stdlib protocol objects; no model/kernel/execution substitute',source_sha256={str(SOURCE):hashlib.sha256(SOURCE.read_bytes()).hexdigest(),str(Path(__file__)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
if __name__=='__main__':
    p=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/review/resident_decode_v11/boundary_reproduction.json';r=reproduce();p.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
