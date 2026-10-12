"""Stdlib layout/value/source proof; no Torch/Triton/GPU execution."""
import ast
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
CANDIDATE=HERE/'baseline32k-D512-prealigned-bool-bias-candidate-v1.py'
CPP=HERE/'sft31-current-attention-keysplit-resume-20261010-torch-attention.cpp'
spec=importlib.util.spec_from_file_location('prealigned_bias_source_CPU',CANDIDATE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
compile(ast.parse(CANDIDATE.read_text()),str(CANDIDATE),'exec');compile(m.KERNEL_SOURCE,'<source-only mask constructor>','exec')
cpp=CPP.read_text();checks=[]
for token in ('attn_mask->dtype() == at::kBool','return at::where(*attn_mask, 0.0','return attn_mask;','constexpr int mem_eff_alignment = 8','if (!aligned_tensor<mem_eff_alignment>(mask))','result_mask = pad_bias<mem_eff_alignment>(mask)','return result_mask.expand_symint','return tensor.sym_stride(-1) == 1','if((*stride) % alignment != 0)'):
 assert token in cpp,token
checks.append('actual native bool0/-inf additivepass/alignment8/allnonlaststrides/unitlast/expandview predicates')
cases=[]
for shape,stride in [((2,1,64,97),(6208,6208,97,1)),((1,1,64,96),(6144,6144,96,1)),((2,32,64,97),(0,0,97,1)),((2,1,3,9),(27,27,9,1)),((1,1,4,9),(0,0,2,0)),((2,1,3,9),(108,108,36,4))]:
 physical,padded,outstride=m.layout(shape,stride);B,H,Q,K=physical;total=B*H*Q*padded
 assert padded%8==0 and padded>=K and outstride[-1]==1 and all(s%8==0 for s in outstride[:-1])
 source_size=sum((shape[i]-1)*stride[i] for i in range(4))+1
 original=[bool(i%3) for i in range(source_size)]
 output=[];seen=[]
 for i in range(total):
  col=i%padded;row=i//padded;q=row%Q;h=(row//Q)%H;b=row//(Q*H)
  seen.append((b,h,q,col))
  allowed=original[b*stride[0]+h*stride[1]+q*stride[2]+col*stride[3]] if col<K else False
  output.append((0. if allowed else float('-inf')) if col<K else 0.)
 assert len(set(seen))==total
 for b in range(shape[0]):
  for h in range(shape[1]):
   for q in range(shape[2]):
    for col in range(K):
     pb=0 if stride[0]==0 else b;ph=0 if stride[1]==0 else h;pq=0 if stride[2]==0 else q
     addr=pb*outstride[0]+ph*outstride[1]+pq*outstride[2]+col
     expected=0. if original[b*stride[0]+h*stride[1]+q*stride[2]+col*stride[3]] else float('-inf')
     assert output[addr]==expected
 assert all(output[i]==0. for i in range(total) if i%padded>=K)
 cases.append(dict(shape=shape,input_stride=stride,physical_shape=physical[:-1]+(padded,),output_stride=outstride,exact_values=True,padding_zero=True,all_writes_once=True))
checks.append('exactlogical0/-inf/padding+0/broadcastaxes/nonunitinputstride/fullphysicalindices')
for shape,strides in [((1,1,2,0),(0,0,0,1)),((1,2,3),(0,0,1)),((1,1,2,9),(0,0,9,-1))]:
 try:m.layout(shape,strides)
 except AssertionError:pass
 else:raise AssertionError('invalidlayoutaccepted')
checks.append('invalidemptyshape/rank/negativeinputstride rejects')
# Source-only condition: unknownsymbolicstrides still cause original padding.
assert 'if (!stride)' in cpp and 'return false;' in cpp;checks.append('unknownsymbolicstride repadding scope held')
assert 'i64=i.to(tl.int64)' in m.KERNEL_SOURCE and 'tl.store(Y+i64,value,i64<TOTAL)' in m.KERNEL_SOURCE
assert 'tl.store(M' not in m.KERNEL_SOURCE;checks.append('64bit offsets/boundedinputread/outputwrite/noinput mutation')
assert all(x in CANDIDATE.read_text() for x in ('forward_relative_L2=.01','gradient_relative_L2=.02','maximum_absolute_error_over_reference_RMS=.25','native_errors=native_errors','candidate(values,mask,False)'))
checks.append('predeclared native/candidate FW+BW referencecontract retained')
plain=subprocess.run([sys.executable,'-B',str(CANDIDATE)],capture_output=True,text=True,timeout=5)
assert plain.returncode==0 and json.loads(plain.stdout)==dict(default_off=True,GPU_calls=0,framework_imports=0)
checks.append('defaultoff noframework imports orGPU')
def pin(p):
 raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
report=dict(schema='baseline32k_D512_prealigned_bool_bias_CPUproof_v1',passed=True,created_UTC=datetime.now(timezone.utc).isoformat(),candidate=pin(CANDIDATE),CPUproof_source=pin(Path(__file__)),native_attention_cpp=pin(CPP),checks=checks,cases=cases,framework_GPU_Docker_queue_calls=0,qualification='CPU exactlayout/value/nativepredicate proof only. ActualTritoncompile/constructorvalues/efficientattentionFWBW/memory/pipeline unknown.')
out=HERE/'baseline32k-D512-prealigned-bool-bias-CPUproof-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(pin(out)))
