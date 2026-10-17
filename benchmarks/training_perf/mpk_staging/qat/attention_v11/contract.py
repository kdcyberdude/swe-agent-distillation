"""Original31B cache/head arithmetic and source-only BF16 weighting fixtures."""
import math,struct

def geometry(config,layer,position):
    c=config['text_config']
    if (c['num_hidden_layers'],c['num_attention_heads'],c['num_key_value_heads'],c['num_global_key_value_heads'],c['sliding_window'],c['num_kv_shared_layers'])!=(60,32,16,4,1024,0):raise ValueError('original31B geometry required')
    if type(layer)is not int or not 0<=layer<60 or type(position)is not int or not 0<=position<32768:raise ValueError('original32K layer/position')
    full=c['layer_types'][layer]=='full_attention';d,nk,window=(512,4,0) if full else (256,16,1024)
    return {'owner':layer,'D':d,'NK':nk,'NQ':32,'window':window,'first':max(0,position-window+1) if window else 0,'stop':position+1,'scale':1.0,'tile':16 if full else 32}

def head(kv_heads,query_head):
    if kv_heads not in (4,16) or type(query_head)is not int or not 0<=query_head<32:raise ValueError('original GQA head')
    return query_head//(32//kv_heads)

def bf16(x):
    bits=struct.unpack('<I',struct.pack('<f',x))[0]
    return struct.unpack('<f',struct.pack('<I',((bits+0x7fff+((bits>>16)&1))>>16)<<16))[0]

def online_scalar(scores,values,tile):
    """CPU mathematical fixture, not native MMA/exp execution or qualification."""
    if tile not in (16,32) or len(scores)!=len(values) or not scores:raise ValueError('complete attention fixture')
    maximum=-math.inf;denominator=0.;acc=0.
    for begin in range(0,len(scores),tile):
        s=scores[begin:begin+tile];v=values[begin:begin+tile];next_max=max(maximum,max(s));alpha=math.exp(maximum-next_max)
        probabilities=[math.exp(x-next_max) for x in s]
        denominator=denominator*alpha+sum(probabilities)
        acc=acc*alpha+sum(bf16(p)*value for p,value in zip(probabilities,v))
        maximum=next_max
    return acc/denominator
