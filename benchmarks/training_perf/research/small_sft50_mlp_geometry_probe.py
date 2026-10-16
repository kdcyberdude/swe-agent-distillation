"""Full retained MLP geometry with the actual three-forward/five-VJP product count."""
import argparse,hashlib,importlib.util,json,os,signal
from pathlib import Path
HERE=Path(__file__).resolve().parent

def load(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('MLP geometry bound')));signal.alarm(210)
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(14*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_fp16_accumulation=False
    fused=load(HERE/'small_sft50_fused_gate.py','geometry_gate');half=load(HERE/'small_sft50_half_cached_owned.py','geometry_half')
    metrics=load(HERE/'sft_mfu_20261013/attention_probe.py','geometry_metrics')
    metrics.POLICY.update(forward_relative_L2_max=.01,gradient_relative_L2_max=.02,forward_max_error_over_reference_peak=.1,gradient_max_error_over_reference_peak=.2)
    meta=json.loads((a.capture/'metadata.json').read_text());cases={};a.output.mkdir(parents=True,exist_ok=True)
    for width,m in meta.items():
        f=a.capture/(width+'.safetensors');assert m['completed'] and hashlib.sha256(f.read_bytes()).hexdigest()==m['sha256']
        cpu=load_file(str(f));x,g=(cpu[n].cuda() for n in ('inputs','incoming'));wg,wu,wd=(cpu[n].cuda() for n in ('gate_proj','up_proj','down_proj'))
        def execute(mode,chunk):
            mm=lambda a,w,gradient=False:half.linear(torch,a,w,gradient=gradient) if mode=='half' else torch.nn.functional.linear(a,w)
            middle=lambda a,b:fused.apply(torch,a,b) if mode=='fused' else torch.nn.functional.gelu(a,approximate='tanh')*b
            outputs=[];gradients=[]
            with torch.no_grad():
                for part in x.split(chunk,dim=1):outputs.append(mm(middle(mm(part,wg),mm(part,wu)),wd))
            for part,dy in zip(x.split(chunk,dim=1),g.split(chunk,dim=1)):
                z=part.detach().requires_grad_(True)
                if mode=='half':
                    gate=mm(z,wg);up=mm(z,wu);act=torch.nn.functional.gelu(gate,approximate='tanh')
                    dm=mm(dy,wd.T,True)
                    du=dm*act;dg=torch.ops.aten.gelu_backward(dm*up,gate,approximate='tanh')
                    dx=mm(du,wu.T,True)+mm(dg,wg.T,True)
                else:
                    inner=middle(mm(z,wg),mm(z,wu));dm=mm(dy,wd.T,True)
                    dx=torch.autograd.grad(inner,z,dm)[0]
                gradients.append(dx.detach())
            return torch.cat(outputs,1),torch.cat(gradients,1)
        refy=[];refg=[]
        for part,dy in zip(x.split(2048,dim=1),g.split(2048,dim=1)):
            z=part.float().requires_grad_(True)
            y=torch.nn.functional.linear(torch.nn.functional.gelu(torch.nn.functional.linear(z,wg.float()),approximate='tanh')*torch.nn.functional.linear(z,wu.float()),wd.float())
            refy.append(y.detach().cpu());refg.append(torch.autograd.grad(y,z,dy.float())[0].cpu())
        oracle={'Y':torch.cat(refy,1).unsqueeze(2),'dX':torch.cat(refg,1).unsqueeze(1)};del refy,refg,y,z
        results={};cases[width]=results
        for mode,chunk in [('native',1024),('native',2048),('native',4096),('native',8192),('fused',1024),('fused',2048),('fused',4096),('half',1024),('half',2048),('half',4096)]:
            label=mode+str(chunk)
            try:
                y,dx=execute(mode,chunk);values={'Y':y.cpu().unsqueeze(2),'dX':dx.cpu().unsqueeze(1)}
                comparisons={n:metrics.metrics(torch,values[n],oracle[n],n) for n in oracle};del y,dx,values
                samples=[]
                for _ in range(3):
                    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);begin.record();result=execute(mode,chunk);end.record();end.synchronize();samples.append(begin.elapsed_time(end)/1000);del result
                results[label]=dict(comparisons=comparisons,seconds=samples,passed=all(v['passed'] for v in comparisons.values()))
            except Exception as e:results[label]=dict(failed=type(e).__name__+': '+str(e))
            (a.output/'result.json').write_text(json.dumps(dict(cases=cases,GPU_UUID=os.environ['CUDA_VISIBLE_DEVICES'],policy=metrics.POLICY,scope='Full32K original represented inputs/weights/incoming gradient, original frozenMLP replay geometry:3forward+5backward GEMMs. Native and fused BF16/FP32; half experimental internal FP16 with BF16 state/boundaries. Operation-only event timings; whole-update verification required.'),indent=2)+'\n')
            print(width,label,results[label].get('seconds',results[label].get('failed')),flush=True)
        del x,g,wg,wu,wd,oracle,cpu
if __name__=='__main__':main()
