"""Original Qwen main/verification/trained-MTP semantic DAG; no executor."""
from pathlib import Path
import hashlib,json,struct
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
MODEL=Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/models/Qwen3.8-27B-FP8')
class Headers:
    def __init__(self):self.index=json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map'];self.cache={};self.hashes={}
    def get(self,key):
        name=self.index[key]
        if name not in self.cache:
            with (MODEL/name).open('rb') as f:
                length=struct.unpack('<Q',f.read(8))[0]
                if length>32*1024*1024:raise ValueError('Unexpected header')
                raw=f.read(length)
            self.cache[name]=json.loads(raw);self.hashes[name]=hashlib.sha256(raw).hexdigest()
        return self.cache[name][key]
class DAG:
    def __init__(self,rows,headers):self.rows=rows;self.headers=headers;self.nodes=[]
    def op(self,name,kind,inputs,width=5120,**attrs):
        self.nodes.append(dict(outputs=[name],op=kind,inputs=list(inputs),shapes=[[self.rows,width]],attrs=attrs));return name
    def norm(self,name,x,weight,residual=None):
        record=self.headers.get(weight)
        if record['dtype']!='BF16' or record['shape']!=[5120]:raise ValueError('Original GemmaRMS weight representation changed')
        if residual is None:return self.op(name,'original_GemmaRMS_weight_plus1',[x,weight],epsilon=1.e-6,weight_offset=1)
        outputs=[name,name+'.residual'];self.nodes.append(dict(outputs=outputs,op='native_fused_add_GemmaRMS',inputs=[x,residual,weight],shapes=[[self.rows,5120]]*2,attrs=dict(weight_offset=1,epsilon=1.e-6,preserve_FP32_add_statistics_and_original_BF16_residual_cast=True)))
        return outputs
    def projection(self,name,x,components):
        records=[];width=0;K=5120
        # Explicit component K comes from original header, never inferred dense.
        for prefix in components:
            w=self.headers.get(prefix+'.weight');N,K=w['shape'];record=dict(prefix=prefix,weight=w)
            if w['dtype']=='F8_E4M3':
                s=self.headers.get(prefix+'.weight_scale_inv')
                if s['dtype']!='BF16' or s['shape']!=[(N+127)//128,(K+127)//128]:raise ValueError('Original FP8 block128 scales changed')
                record['original_scale']=s;record['native_scale']='Exact original BF16->FP32 promotion, no new scales'
            elif w['dtype']!='BF16':raise ValueError('Original projection dtype changed')
            records.append(record);width+=N
        if len({r['weight']['shape'][1] for r in records})!=1 or len({r['weight']['dtype'] for r in records})!=1:raise ValueError('Invalid native fused projection components')
        fp8=records[0]['weight']['dtype']=='F8_E4M3'
        inputs=[x]
        if fp8:
            activation=name+'.activation_fp8';scale=name+'.activation_scale'
            self.nodes.append(dict(outputs=[activation,scale],op='native_dynamic_E4M3_block128_quantize',inputs=[x],shapes=[[self.rows,K],[self.rows,(K+127)//128]],attrs=dict(output_dtypes=['E4M3FN','FP32'],original_quantizer_missing=True)))
            inputs=[activation,scale]
        return self.op(name,'original_FP8_projection' if fp8 else 'original_BF16_projection',inputs+list(components),width,K=K,components=records,output_dtype='BF16',native_FP8='K128blocks: FP8K32MMA_FP32dot;mul(dot,As),fma(product,Ws,acc),BF16final' if fp8 else None)
    def layer(self,prefix,x,residual,kind):
        if residual is None:
            residual=x;x=self.norm(prefix+'.input_norm',x,prefix+'.input_layernorm.weight')
        else:x,residual=self.norm(prefix+'.input_norm',x,prefix+'.input_layernorm.weight',residual)
        if kind=='linear_attention':
            s=prefix+'.linear_attn'
            for suffix,shape in [('conv1d.weight',[10240,1,4]),('A_log',[48]),('dt_bias',[48]),('norm.weight',[128])]:
                record=self.headers.get(s+'.'+suffix)
                if record['dtype']!='BF16' or record['shape']!=shape:raise ValueError('Original GDN checkpoint buffer metadata changed')
            qkvz=self.projection(s+'.qkvz',x,[s+'.in_proj_qkv',s+'.in_proj_z'])
            ba=self.projection(s+'.ba',x,[s+'.in_proj_b',s+'.in_proj_a'])
            conv=self.op(s+'.postconv','original_causal_conv4_SiLU',[qkvz,s+'.conv1d.weight','BF16_conv_state.'+prefix,'native_MTP_control'],10240,original_qkv_channels=10240,z_bypasses_conv=True,BF16_conv_state_width=7,layout='nativeSD_orDS_declared_not_reinterpreted',state_effect='Read/write original BF16 convolution history; DS[slots,10240,7] orSD[slots,7,10240] actual declaration required')
            gdn=self.op(s+'.gdn','original_FP32_GDN_gated_RMS_SiLU',[conv,qkvz,ba,s+'.A_log',s+'.dt_bias',s+'.norm.weight','FP32_recurrent_state.'+prefix,'native_MTP_control'],6144,H=16,HV=48,GQA=3,key_dim=128,value_dim=128,norm_weight_offset=0,scale=128**-.5,native_A_log_FP32_from_original_checkpoint=True,core_output_BF16_before_gated_norm=True,FP32_state=True,query_rows=self.rows,all_temporal_slots_preserved=True)
            self.nodes[-1]['outputs'].append(s+'.FP32_state_after')
            self.nodes[-1]['shapes'].append(['state_slots',48,128,128])
            self.nodes[-1]['attrs']['state_alias']='Original native input FP32 state mutated, controlled by original slot mapping; no conversion'
            x=self.projection(s+'.out',gdn,[s+'.out_proj'])
        else:
            s=prefix+'.self_attn'
            for suffix in ('q_norm.weight','k_norm.weight'):
                record=self.headers.get(s+'.'+suffix)
                if record['dtype']!='BF16' or record['shape']!=[256]:raise ValueError('Original full attention QK norm metadata changed')
            qkv=self.projection(s+'.qkv',x,[s+'.q_proj',s+'.k_proj',s+'.v_proj'])
            q=self.op(s+'.q_gate','native_perhead_Q_gate_split',[qkv],12288,shape_before_split=[self.rows,24,512],query_perhead=256,gate_perhead=256)
            qk=self.op(s+'.qk_rope','native_GemmaRMS_QK_and_mRoPE',[q,qkv,s+'.q_norm.weight',s+'.k_norm.weight','positions'],7168,Qheads=24,KVheads=4,D=256,scale=256**-.5,weight_offset=1,partial_rotary=.25,mrope_sections=[11,11,10],interleaved=True)
            kv=self.op(s+'.KV_write','original_BF16_paged_KV_store',[qk,qkv,'positions','BF16_KV.'+prefix],2048,KVheads=4,D=256)
            att=self.op(s+'.attention','native_full_causal_attention',[qk,kv,'positions'],6144,Qheads=24,KVheads=4,D=256,scale=256**-.5,BF16_KV=True)
            gate=self.op(s+'.gated','native_BF16_sigmoid_gate_mul',[att,q],6144,activation='sigmoid_notSiLU')
            x=self.projection(s+'.out',gate,[s+'.o_proj'])
        x,residual=self.norm(prefix+'.post_norm',x,prefix+'.post_attention_layernorm.weight',residual)
        z=self.projection(prefix+'.mlp.gate_up',x,[prefix+'.mlp.gate_proj',prefix+'.mlp.up_proj'])
        z=self.op(prefix+'.mlp.silu_mul','native_SiLUAndMul',[z],17408,preserve_original_cast_fusion=True)
        x=self.projection(prefix+'.mlp.down',z,[prefix+'.mlp.down_proj']);return x,residual
    def execute(self,*args):raise NotImplementedError('Semantic graph only; original native projection/state/MTP execution missing')
def main_graph(config,headers,rows):
    c=config['text_config'];qc=config['quantization_config']
    if qc['fmt']!='e4m3' or qc['activation_scheme']!='dynamic' or qc['weight_block_size']!=[128,128]:raise ValueError('Original FP8 quantization required')
    if (c['hidden_size'],c['num_hidden_layers'],c['linear_num_key_heads'],c['linear_num_value_heads'],c['mtp_num_hidden_layers'])!=(5120,64,16,48,1) or rows not in (1,5):raise ValueError('Original B1 or targetMTP5 geometry required')
    embedding=headers.get('model.language_model.embed_tokens.weight')
    if embedding['dtype']!='BF16' or embedding['shape']!=[248320,5120]:raise ValueError('Original untied BF16 embedding metadata required')
    g=DAG(rows,headers);x=g.op('embedding','original_BF16_lookup',['input_ids','model.language_model.embed_tokens.weight']);residual=None
    for i,kind in enumerate(c['layer_types']):x,residual=g.layer(f'model.language_model.layers.{i}',x,residual,kind)
    x,_=g.norm('final_norm',x,'model.language_model.norm.weight',residual)
    g.projection('logits',x,['lm_head']);return g
def mtp_graph(config,headers):
    if config['text_config']['mtp_num_hidden_layers']!=1:raise ValueError('Original trained layer reused four steps required')
    g=DAG(1,headers);e=g.op('mtp.embedding','original_BF16_lookup',['draft_input_ids','shared_main_embedding'])
    e=g.norm('mtp.embedding_norm',e,'mtp.pre_fc_norm_embedding.weight');h=g.norm('mtp.hidden_norm','previous_target_or_draft_hidden','mtp.pre_fc_norm_hidden.weight')
    x=g.op('mtp.concat','concat_embedding_THEN_hidden',[e,h],10240)
    x=g.projection('mtp.fc',x,['mtp.fc']);x,residual=g.layer('mtp.layers.0',x,None,'full_attention');x,_=g.norm('mtp.final_norm',x,'mtp.norm.weight',residual)
    g.projection('mtp.logits',x,['lm_head']);return g
