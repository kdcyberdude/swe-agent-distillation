"""Original31B QAT text B1 decode semantic DAG only, never executable inference."""
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib,json,struct
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
CONFIG=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json'
MODEL=CONFIG.parent/'model.safetensors'
@dataclass(frozen=True)
class Node:
    name:str
    op:str
    inputs:tuple
    shape:tuple
    attrs:dict
class Graph:
    def __init__(self):self.nodes=[]
    def add(self,name,op,inputs,shape,**attrs):
        if any(t.name==name for t in self.nodes):raise ValueError('Duplicate graph output')
        self.nodes.append(Node(name,op,tuple(inputs),tuple(shape),attrs));return name
    def execute(self,*args):raise NotImplementedError('Semantic DAG only; full original-QAT projection and attention runtime missing')
def read_header():
    with MODEL.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        if n>32*1024*1024:raise ValueError('Unexpected original checkpoint header size')
        raw=f.read(n)
    return json.loads(raw),hashlib.sha256(raw).hexdigest()
def graph(config,header):
    c=config['text_config'];q=config['quantization_config']['config_groups']['group_0']['weights']
    if (c['hidden_size'],c['num_hidden_layers'],c['intermediate_size'],c['num_attention_heads'],c['num_key_value_heads'],c['num_global_key_value_heads'])!=(5376,60,21504,32,16,4):raise ValueError('Require actual original31B geometry')
    if c['num_kv_shared_layers'] or c['hidden_size_per_layer_input'] or c['enable_moe_block'] or c['use_double_wide_mlp']:raise ValueError('Actual31B has no sharedKV/PLE/MoE/doubledMLP')
    if (q['num_bits'],q['group_size'],q['symmetric'],q['strategy'])!=(4,32,True,'group') or c['hidden_activation']!='gelu_pytorch_tanh':raise ValueError('Original QAT representation/activation changed')
    H=c['hidden_size'];I=c['intermediate_size'];g=Graph();shapes={}
    def op(name,typ,inputs,shape,**attrs):
        out=g.add(name,typ,inputs,shape,**attrs);shapes[out]=shape;return out
    def norm(name,x,weight,width):return op(name,'rmsnorm_bf16',[x]+([weight] if weight else []),shapes[x],epsilon=c['rms_norm_eps'],normalized_width=width,weight_offset=0,FP32_statistics=True,BF16_norm_before_weight=True)
    def projection(name,x,components):
        N=0;K=shapes[x][-1];records=[]
        for prefix,n in components:
            key='model.language_model.'+prefix
            packed=header[key+'.weight_packed'];scale=header[key+'.weight_scale']
            if packed['dtype']!='I32' or packed['shape']!=[n,K//8] or scale['dtype']!='BF16' or scale['shape']!=[n,K//32]:raise ValueError('Original packed projection header mismatch: '+prefix)
            records.append(dict(checkpoint_prefix=key,packed=packed,scales=scale,output_rows=n));N+=n
        return op(name,'original_qat_projection',[x]+[r['checkpoint_prefix'] for r in records],(1,N),K=K,N=N,components=records,representation='offset8 signedint4/group32 packedK I32; original BF16 scales',device_contract='original native BF16 group dequant/casts then FP32 MMA and original native splitK/reduction; fullK missing',lowering='missing fullK/fullN original-QAT task; Task126 onlyM1N64K128 partial dot')
    emb='model.language_model.embed_tokens.weight'
    if header[emb]['dtype']!='BF16' or header[emb]['shape']!=[262144,H]:raise ValueError('Original tied BF16 embedding/head required')
    x=op('embedding','lookup',['token',emb],(1,H),TaskType=125,status='shape-compatible API;31B numerical unqualified')
    x=op('hidden','original_bf16_scalar_mul',[x,'normalizer'],(1,H),scalar='sqrt5376 cast originalBF16',TaskType=125)
    for layer,kind in enumerate(c['layer_types']):
        s=f'layers.{layer}';full=kind=='full_attention';D=512 if full else 256;NK=4 if full else 16;NQ=32
        residual=x;n=norm(s+'.input_norm',x,s+'.input_layernorm.weight',H)
        prefix=s+'.self_attn.';components=[(prefix+'q_proj',NQ*D),(prefix+'k_proj',NK*D),(prefix+('k_proj' if full else 'v_proj'),NK*D)]
        qkv=projection(s+'.qkv',n,components)
        qkv_node=g.nodes[-1];qkv_node.attrs.update(native_fused='QKVParallelLinear',K_weights_duplicated_into_V=full)
        parts=[]
        for label,heads,offset in [('q',NQ,0),('k',NK,NQ*D),('v',NK,(NQ+NK)*D)]:
            z=op(s+'.'+label,'slice',[qkv],(1,heads*D),offset=offset,length=heads*D,TaskType=125)
            z=norm(s+'.'+label+'_norm',z,None if label=='v' else prefix+label+'_norm.weight',D)
            if label!='v':z=op(s+'.'+label+'_rope','original_gemma_rope',[z,'position','rope.'+kind],shapes[z],head_dim=D,heads=heads,rope=c['rope_parameters'][kind],TaskType=123,status='shape-compatible but actual originalcache/native gates pending')
            parts.append(z)
        written=op(s+'.cache_write','native_multihead_kv_store',[parts[1],parts[2],'position',f'cache.{layer}'],(),owner=layer,KV_heads=NK,head_dim=D,status='missing multiKV task;127 onlyNK1')
        a=op(s+'.attention','native_multihead_attention',[parts[0],written,'position'],(1,NQ*D),NQ=NQ,NK=NK,D=D,GQA=NQ//NK,window=0 if full else 1024,scale=1.,native_BF16_probability_cast=True,status='missing exact31B attention;124 onlyNQ8/NK1/window512')
        a=projection(s+'.o',a,[(prefix+'o_proj',H)])
        a=norm(s+'.post_attention',a,s+'.post_attention_layernorm.weight',H)
        x=op(s+'.attn_residual','bf16_add',[a,residual],(1,H),TaskType=125)
        residual=x;n=norm(s+'.pre_ff',x,s+'.pre_feedforward_layernorm.weight',H)
        a=projection(s+'.gate_up',n,[(s+'.mlp.gate_proj',I),(s+'.mlp.up_proj',I)])
        a=op(s+'.gelu_mul','bf16_gelu_tanh_then_mul',[a],(1,I),BF16_gate_before_mul=True,TaskType=125)
        a=projection(s+'.down',a,[(s+'.mlp.down_proj',H)])
        a=norm(s+'.post_ff',a,s+'.post_feedforward_layernorm.weight',H)
        x=op(s+'.ff_residual','bf16_add',[a,residual],(1,H),TaskType=125)
        x=op(s+'.scaled','original_scalar_mul',[x,s+'.layer_scalar'],(1,H),original_scalar_dtype='require actual checkpoint/loaded metadata, no implicit cast',TaskType=125)
    x=norm('final_norm',x,'norm.weight',H)
    x=op('logits','original_bf16_dense_head',[x,emb],(1,262144),quantized=False,tied_embedding=True,status='shape-compatible genericBF16API, native numerical unqualified')
    for name,typ in [('logits_div','bf16_div30'),('logits_tanh','bf16_tanh'),('logits_softcap','bf16_mul30')]:x=op(name,typ,[x],(1,262144),TaskType=125)
    return g
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();header,h=read_header();g=graph(json.loads(CONFIG.read_text()),header)
    native=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    paths=[CONFIG,Path(__file__),*[native/x for x in ('model_executor/models/gemma4.py','transformers_utils/configs/gemma4.py','model_executor/layers/activation.py','model_executor/layers/logits_processor.py','ir/ops/layernorm.py','model_executor/layers/rotary_embedding/gemma4_rope.py')]]
    a.output.write_text(json.dumps(dict(scope='Original31B text B1 one-token semanticDAG; not executable or quality qualified',context=32768,compaction=24576,PLE=False,shared_KV=False,KV_owners=60,header_sha256=h,checkpoint_payload_bytes_loaded=0,nodes=[asdict(n) for n in g.nodes],source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}),indent=2)+'\n')
