"""Exact closed selected-E2B evidence binding; no Torch import on module import."""
import hashlib,json
from pathlib import Path
BASE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b32k_vllm030_mirage_v3/runs/20261016T145657Z-f65d7229/mirage/actual_inputs/gpu-5e863c21-e0f3-44d3-5f6e-806a9e1efb67')
REPORT_SHA='623624edda4a969fe6715f712f786eda3d72607ea4f539033b019056c4bb9d43'
def inventory():
    path=BASE/'report.json'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=REPORT_SHA:raise ValueError('closed actual-input report changed')
    report=json.loads(path.read_text());out=[]
    for layer,n in ((0,12288),(15,24576)):
        name=f'language_model.model.layers.{layer}.mlp.gate_up_proj'
        row=next(r for r in report['layers'] if r['name']==name)
        if row['shape']!=[n,1536]:raise ValueError('closed original model projection shape changed')
        path=BASE/(name+'.pt')
        out.append({'layer':layer,'name':name,'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size,'weight_sha256':row['record']['weight_sha256'],'shape':[n,1536]})
    return out

def load_cpu(expected):
    """Bounded explicitly admitted CPU snapshot read, no CUDA initialization."""
    import torch
    if expected!=inventory():raise ValueError('retained exact original input inventory changed')
    out={}
    for row in expected:
        data=torch.load(row['path'],map_location='cpu',weights_only=True)
        n,k=row['shape']
        for key,shape,dtype in [('x',(1,k),torch.bfloat16),('native',(1,n),torch.bfloat16),('reference',(1,n),torch.float64)]:
            t=data[key]
            if tuple(t.shape)!=shape or t.dtype!=dtype or t.device.type!='cpu' or not t.is_contiguous():raise ValueError('retained represented-input schema changed')
        out[row['layer']]={**data,'weight_sha256':row['weight_sha256'],'snapshot_sha256':row['sha256']}
    return out
