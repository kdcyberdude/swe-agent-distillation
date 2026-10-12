"""Default-off synthetic canonical packed/r32 operation; one-GPU shard emulation."""
import argparse, ast, hashlib, importlib.util, json, math, os, pathlib, sys, time, traceback, types
KERNEL_SHA='3a01b7d048ffae27b295ee8c316d5084165a5e3f370ff73f649be20692b4cc19'
MODEL_SHA='406b7f1dfd3fc3457c0f64ffa291690c371b2e4092635a5b89160659fc6c2f13'
TOLS={'native':{'Y':.005,'dX':.01,'dA':.01,'dB':.01},'column':{'Y':.005,'dX':.01,'dA':.01,'dB':.01},'row':{'Y':.02,'dX':.02,'dA':.02,'dB':.02}}
MAX_VRAM=2*2**30; MAX_OUTPUT=32*2**20

def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def nibble(word,k):return ((word >> (4*(k%8))) & 15)-8
def boundaries(O,I,style):
    assert O>0 and I>0 and O%4==0 and I%128==0 and style in ('column','row')
    return [(j*O//4,(j+1)*O//4) if style=='column' else (j*I//4,(j+1)*I//4) for j in range(4)]

def private_native(kernel_path,model_path):
    """Exact retained kernel; omit only unrelated global PEFT merge-hook installation."""
    assert sha(kernel_path)==KERNEL_SHA and sha(model_path)==MODEL_SHA
    for name in ('packed_operation_native','packed_operation_native.models','packed_operation_native.kernels'):
        assert name not in sys.modules
        package=types.ModuleType(name);package.__path__=[];sys.modules[name]=package
    name='packed_operation_native.kernels.int4_packed'
    spec=importlib.util.spec_from_file_location(name,kernel_path);kernel=importlib.util.module_from_spec(spec);sys.modules[name]=kernel;spec.loader.exec_module(kernel)
    source=model_path.read_text();call='\npatch_peft_merge_for_int4_packed_linears()\n';assert source.count(call)==1
    modified=source.replace(call,'\n');assert modified+'patch_peft_merge_for_int4_packed_linears()\n'==source
    model=types.ModuleType('packed_operation_native.models.compressed_tensors_int4');model.__file__=str(model_path);model.__package__='packed_operation_native.models';sys.modules[model.__name__]=model
    exec(compile(modified,str(model_path),'exec',dont_inherit=True),model.__dict__)
    return kernel,model

def module_from_view(torch,native,packed,scales,O,I):
    assert tuple(packed.shape)==(O,I//8) and tuple(scales.shape)==(O,I//32)
    cls=native.Int4PackedLinear;module=cls.__new__(cls);torch.nn.Module.__init__(module)
    module.in_features=I;module.out_features=O;module._int4_bits=4;module._int4_group_size=32;module._int4_dtype=torch.bfloat16
    module.register_parameter('weight_packed',torch.nn.Parameter(packed,requires_grad=False))
    module.register_parameter('weight_scale',torch.nn.Parameter(scales,requires_grad=False));module.register_parameter('bias',None)
    module.register_buffer('weight_shape',torch.tensor([O,I],device=packed.device,dtype=torch.int64));module.train(True)
    assert module.quant_state.layout is None and module.quant_state._launch is None and module.quant_state._fast is None
    return module

def scalar_reference(torch,X,W,A,B,G):
    """FP32 oracle on represented BF16 X/W/G and unchanged FP32 A/B; TF32 disabled."""
    x,w,g=X.float(),W.float(),G.float();z=x@A.t();gb=g@B
    values=dict(Y=x@w.t()+2*z@B.t(),dX=g@w+2*gb@A,dA=2*gb.t()@x,dB=2*g.t()@z)
    ax,aw,ag,aa,ab=x.abs(),w.abs(),g.abs(),A.abs(),B.abs()
    absolute=dict(Y=ax@aw.t()+2*(ax@aa.t())@ab.t(),dX=ag@aw+2*(ag@ab)@aa,dA=2*(ag@ab).t()@ax,dB=2*ag.t()@(ax@aa.t()))
    return values,absolute

def ordinary_peft(module,x,A,B):
    # Exact ordinary single-adapter PEFT order: base BF16, FP32 adapter/scaling, result BF16.
    base=module(x);return (base+((x.to(A.dtype)@A.t())@B.t())*2).to(base.dtype)

def evaluate(torch,modules,style,X,A,B,G):
    x=X.clone().requires_grad_();a=A.clone().requires_grad_();b=B.clone().requires_grad_()
    if style=='native':
        y=ordinary_peft(modules[0],x,a,b);dx,da,db=torch.autograd.grad(y,(x,a,b),G)
    else:
        xs=[];As=[];Bs=[];ys=[]
        for module,(lo,hi) in zip(modules,boundaries(B.shape[0],A.shape[1],style)):
            xs.append((X if style=='column' else X[:,lo:hi]).clone().requires_grad_())
            As.append((A if style=='column' else A[:,lo:hi]).clone().requires_grad_())
            Bs.append((B[lo:hi] if style=='column' else B).clone().requires_grad_())
            ys.append(ordinary_peft(module,xs[-1],As[-1],Bs[-1]))
        y=torch.cat(ys,dim=-1) if style=='column' else torch.stack(ys).sum(0)
        grads=torch.autograd.grad(y,tuple(xs+As+Bs),G);gx,ga,gb=grads[:4],grads[4:8],grads[8:]
        # SUM once, never average: one logical loss adjoint already represented by G.
        dx=torch.stack(gx).sum(0) if style=='column' else torch.cat(gx,dim=-1)
        da=torch.stack(ga).sum(0) if style=='column' else torch.cat(ga,dim=-1)
        db=torch.cat(gb,dim=0) if style=='column' else torch.stack(gb).sum(0)
    return dict(Y=y.detach(),dX=dx.detach(),dA=da.detach(),dB=db.detach())

def screen(torch,value,ref,sum_abs,relative_limit):
    error=(value.float()-ref).abs();rms=torch.sqrt(torch.mean(ref.square()));rel=torch.linalg.vector_norm(error)/torch.linalg.vector_norm(ref).clamp_min(1e-30)
    # Conservative BF16 intermediate-rounding envelope; FP32 gamma uses at most 512 dot terms.
    gamma=(512*2**-24)/(1-512*2**-24);u=2**-8
    ulp=torch.pow(2.,torch.floor(torch.log2(ref.abs().clamp_min(2**-126)))-7)
    bound=(8*u+2*gamma)*sum_abs+64*2**-24*rms+2*ulp
    ratio=error/bound.clamp_min(1e-30);worst=torch.argmax(ratio.flatten());index=int(worst.item())
    result=dict(finite=bool(torch.isfinite(value).all().item()),relative_L2=float(rel.item()),limit=relative_limit,
        coordinate_outliers=int((error>bound).sum().item()),max_normalized_error=float(ratio.max().item()),
        worst_flat_index=index,worst_error=float(error.flatten()[index].item()),worst_bound=float(bound.flatten()[index].item()))
    result['passed']=result['finite'] and result['relative_L2']<=relative_limit and result['coordinate_outliers']==0
    return result

def run(args):
    plan=json.loads(args.plan.read_text());assert plan['root_authorized_once'] and plan['source_review_passed'] and plan['dispatch_allowed']
    assert plan['worker_sha256']==sha(__file__) and plan['consumer_seconds']==90 and plan['synthetic_only'] and plan['single_GPU_emulation']
    assert plan['boot_id']==pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert 0<=time.time()-plan['issued_unix']<=90 and time.time()<plan['expires_unix']
    assert os.environ['CUDA_VISIBLE_DEVICES']==plan['GPU_UUID'] and set(os.sched_getaffinity(0))==set(plan['CPU_ids'])
    started=time.monotonic();args.output.mkdir(exist_ok=False)
    report=dict(schema=1,closed=False,passed=False,cases=[],representation=[],scope='Synthetic one-GPU four-shard emulation; native packed training primitive plus ordinary FP32 PEFT route. No distributed collectives, active-model binding, optimizer or quality qualification.',tolerances=TOLS)
    try:
        import torch
        torch.set_num_threads(1);assert torch.cuda.device_count()==1;torch.cuda.set_device(0)
        props=torch.cuda.get_device_properties(0)
        assert str(props.uuid).removeprefix('GPU-').lower()==plan['GPU_UUID'].removeprefix('GPU-').lower() and [props.major,props.minor]==plan['SM']
        torch.backends.cuda.matmul.allow_tf32=False
        os.environ['UNSLOTH_INT4_LAYOUT']='tinygemm'
        report.update(torch_version=torch.__version__,GPU_UUID=str(props.uuid),SM=[props.major,props.minor],TF32=False,native_layout_request='tinygemm')
        kernel,native=private_native(args.native_kernel,args.native_model)
        generator=torch.Generator(device='cuda').manual_seed(2026101301);O=I=512
        q=torch.randint(0,16,(O,I),device='cuda',dtype=torch.int64,generator=generator)
        shifts=torch.arange(8,device='cuda',dtype=torch.int64)*4
        packed=(q.reshape(O,I//8,8)<<shifts).sum(-1).to(torch.int32)
        scales=(torch.randint(1,128,(O,I//32),device='cuda',generator=generator).float()/1024).to(torch.bfloat16)
        W=((q.float()-8)*scales.repeat_interleave(32,dim=1).float()).to(torch.bfloat16);del q
        whole=module_from_view(torch,native,packed,scales,O,I);columns=[];rows=[]
        for lo,hi in boundaries(O,I,'column'):columns.append(module_from_view(torch,native,packed[lo:hi],scales[lo:hi],hi-lo,I))
        for lo,hi in boundaries(O,I,'row'):rows.append(module_from_view(torch,native,packed[:,lo//8:hi//8],scales[:,lo//32:hi//32],O,hi-lo))
        assert torch.equal(whole.dequantize_weight(),W)
        assert torch.equal(torch.cat([m.dequantize_weight() for m in columns],0),W)
        assert torch.equal(torch.cat([m.dequantize_weight() for m in rows],1),W)
        report['canonical_view_reconstruction_exact']=True
        for name,modules in [('native',[whole]),('column',columns),('row',rows)]:
            for j,module in enumerate(modules):
                # Canonical view is checked first; only then clone contiguously for native in-place repack.
                module.weight_packed=torch.nn.Parameter(module.weight_packed.clone().contiguous(),requires_grad=False)
                module.__dict__.pop('_int4_quant_state',None);qs=module.quant_state
                before=module.dequantize_weight();layout=kernel.int4_repack_(module.weight_packed,qs)
                assert layout=='tinygemm','Native TinyGEMM repack unavailable: keep HELD, no silent fallback'
                assert torch.equal(before,module.dequantize_weight())
                report['representation'].append(dict(style=name,shard=j,layout=layout,exact_BF16_decode=True,shape=list(qs.shape),training=qs.training))
        A=torch.randn((32,I),device='cuda',dtype=torch.float32,generator=generator)/32
        B=torch.randn((O,32),device='cuda',dtype=torch.float32,generator=generator)/32
        for M in (1,17,128):
            X=(torch.randn((M,I),device='cuda',generator=generator)/4).to(torch.bfloat16)
            G=(torch.randn((M,O),device='cuda',generator=generator)/8).to(torch.bfloat16)
            for zero_B in (False,True):
                assert time.monotonic()-started<80,'Preset internal cost bound'
                b=torch.zeros_like(B) if zero_B else B;reference,absolute=scalar_reference(torch,X,W,A,b,G)
                controls={}
                for style,modules in [('native',[whole]),('column',columns),('row',rows)]:
                    values=evaluate(torch,modules,style,X,A,b,G)
                    metrics={key:screen(torch,values[key],reference[key],absolute[key],TOLS[style][key]) for key in TOLS[style]}
                    norm=torch.sqrt(values['dA'].float().square().sum()+values['dB'].float().square().sum())
                    refnorm=torch.sqrt(reference['dA'].square().sum()+reference['dB'].square().sum())
                    norm_error=float(((norm-refnorm).abs()/refnorm.clamp_min(1e-30)).item())
                    structural=not zero_B or bool((values['dA']==0).all().item())
                    nonvacuous=bool((values['dB']!=0).any().item())
                    controls[style]=dict(metrics=metrics,logical_parameter_gradient_norm_once=float(norm.item()),norm_relative_error=norm_error,zero_B_A_gradient_exact=structural,B_gradient_nonzero=nonvacuous,passed=all(v['passed'] for v in metrics.values()) and norm_error<=.02 and structural and nonvacuous)
                    del values
                report['cases'].append(dict(M=M,zero_B=zero_B,results=controls,passed=all(v['passed'] for v in controls.values())))
                assert torch.cuda.max_memory_allocated()<=MAX_VRAM
        report['passed']=len(report['cases'])==6 and len(report['representation'])==9 and all(c['passed'] for c in report['cases'])
        assert all(p.grad is None for m in [whole]+columns+rows for p in m.parameters()),'Frozen packed/scales must have no gradients'
        report.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),represented_values='Same synthetic canonical words, BF16 scales/W/X/G and FP32 A/B shared by full/sharded/FP32 oracle.')
    except BaseException as error:
        report.update(error=type(error).__name__+': '+str(error)[:4096],traceback=traceback.format_exc()[-8192:])
    finally:
        report.update(closed=True,seconds=time.monotonic()-started,worker_sha256=sha(__file__))
        raw=json.dumps(report,indent=2)+'\n';assert len(raw.encode())<=MAX_OUTPUT;(args.output/'result.json').write_text(raw)
    return 0 if report['passed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=pathlib.Path);parser.add_argument('--output',type=pathlib.Path)
    parser.add_argument('--native-kernel',type=pathlib.Path);parser.add_argument('--native-model',type=pathlib.Path);args=parser.parse_args()
    if args.run:
        assert args.plan and args.output and args.native_kernel and args.native_model
        raise SystemExit(run(args))
    print('{"default_off":true,"framework_GPU_Docker_queue_calls":0}')
