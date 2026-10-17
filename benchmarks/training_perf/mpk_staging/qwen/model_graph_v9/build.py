from pathlib import Path
import hashlib,json
from graph import MODEL,ROOT,Headers,main_graph,mtp_graph
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    config=json.loads((MODEL/'config.json').read_text());h=Headers();main=main_graph(config,h,1);target=main_graph(config,h,5);draft=mtp_graph(config,h)
    native=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm';here=Path(__file__).parent
    paths=[MODEL/'config.json',MODEL/'model.safetensors.index.json',*here.glob('*.py'),*[native/n for n in ('model_executor/models/qwen3_5.py','model_executor/models/qwen3_next.py','model_executor/models/qwen3_5_mtp.py','model_executor/layers/layernorm.py','model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py','model_executor/layers/mamba/mamba_utils.py','v1/worker/mamba_utils.py','v1/spec_decode/llm_base_proposer.py','v1/spec_decode/metadata.py','model_executor/layers/quantization/utils/fp8_utils.py','_custom_ops.py')]]
    result=dict(scope='Semantic text B1 main/targetMTP5/shared trained-MTP step; no executable model runtime',context=32768,compaction=24576,reasoning='xhigh',trained_MTP_k=4,shared_MTP_layer_repetitions=[0,0,0,0],original_precision=dict(projections='OriginalE4M3/block128 plus actualBF16 exemptions',recurrent_state='FP32',KV='BF16'),main=main.nodes,target_verification_5=target.nodes,trained_MTP_step=draft.nodes,checkpoint_header_sha256=h.hashes,checkpoint_tensor_payload_bytes_loaded=0,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    a.output.write_text(json.dumps(result,indent=2)+'\n')
