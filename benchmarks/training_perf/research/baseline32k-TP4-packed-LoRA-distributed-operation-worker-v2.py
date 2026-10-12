"""Default-off M17 packed/r32 four-rank SUM qualification; manual operation VJPs."""
import argparse,datetime,hashlib,importlib.util,json,os,pathlib,sys,time,traceback
ORIGINAL_SHA='cc11e28bd751adc8813732567bef29a8cda6cf745ca3fcee68a23a07ce956c8d'
BASIS_SHA='2f11283d8938ef5cb03c16e6dbb4823f8c845891a2c386df4947e4fa1e558987'
PHYSICAL=[2,3,4,5]
UUIDS=['GPU-ef79a5da-b848-4f9d-0757-fef2c475b445','GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
       'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c','GPU-1738707b-dfa6-96df-839a-a291d4272011']
SMS=[(8,9),(8,9),(8,9),(12,0)];PRODUCER=1
DIRECT_GUARD_SHA='f22f7abfc1a66a6df6b2b124dac473f74b19fb85e817dba0ae1deb89b0c8a159'
def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def validate(plan,rank,boot,now):
    assert plan['root_authorized_once'] and plan['source_review_passed'] and plan['dispatch_allowed']
    assert plan['boot_id']==boot and 0<=now-plan['issued_unix']<=120 and now<plan['expires_unix']<=plan['issued_unix']+210
    assert plan['physical_GPUs']==PHYSICAL and plan['GPU_UUIDs']==UUIDS and plan['excluded_GPU']==6
    assert (plan['consumer_seconds'],plan['parent_seconds'],plan['queue_seconds'])==(120,150,180)
    assert plan['synthetic_only'] and plan['manual_VJP_operation_only'] and 0<=rank<4

def gather(torch,dist,value,axis,ledger,label):
    source=value.detach().contiguous();parts=[torch.empty_like(source) for _ in range(4)]
    dist.all_gather(parts,source);ledger.append(dict(operation='all_gather',label=label,dtype=str(source.dtype),local_shape=list(source.shape)))
    return torch.cat(parts,dim=axis)
def summed(dist,value,ledger,label):
    result=value.detach().contiguous().clone();dist.all_reduce(result)
    ledger.append(dict(operation='all_reduce_SUM',label=label,dtype=str(result.dtype),shape=list(result.shape)))
    return result

def distributed_vjp(torch,dist,original,module,style,rank,X,A,B,G,ledger):
    lo,hi=original.boundaries(B.shape[0],A.shape[1],style)[rank]
    x=(X if style=='column' else X[:,lo:hi]).clone().requires_grad_()
    a=(A if style=='column' else A[:,lo:hi]).clone().requires_grad_()
    b=(B[lo:hi] if style=='column' else B).clone().requires_grad_()
    y=original.ordinary_peft(module,x,a,b)
    # This is ONE logical adjoint. Collectives are outside autograd; do not apply a DP /4.
    incoming=G[:,lo:hi].contiguous() if style=='column' else G
    dx,da,db=torch.autograd.grad(y,(x,a,b),incoming)
    if style=='column':
        Y=gather(torch,dist,y,1,ledger,'column_Y')
        dX=summed(dist,dx,ledger,'column_dX_BF16')
        dA=summed(dist,da,ledger,'column_replicated_dA_FP32')
        dB=gather(torch,dist,db,0,ledger,'column_owned_dB')
        owned_norm2=db.float().square().sum()+(dA.float().square().sum() if rank==0 else 0)
    else:
        Y=summed(dist,y,ledger,'row_Y_BF16')
        dX=gather(torch,dist,dx,1,ledger,'row_owned_dX')
        dA=gather(torch,dist,da,1,ledger,'row_owned_dA')
        dB=summed(dist,db,ledger,'row_replicated_dB_FP32')
        owned_norm2=da.float().square().sum()+(dB.float().square().sum() if rank==0 else 0)
    norm2=summed(dist,owned_norm2,ledger,style+'_logical_norm_FP32_once')
    return dict(Y=Y,dX=dX,dA=dA,dB=dB),norm2.sqrt()

def generate_replay(torch,rank,device):
    """Producer is the same physical GPU3 as the earned fixture, not a cross-SM RNG assumption."""
    shapes=[((512,64),torch.int32),((512,16),torch.bfloat16),((32,512),torch.float32),
            ((512,32),torch.float32),((17,512),torch.bfloat16),((17,512),torch.bfloat16)]
    if rank!=PRODUCER:return [torch.empty(shape,device=device,dtype=dtype) for shape,dtype in shapes]
    generator=torch.Generator(device=device).manual_seed(2026101301)
    q=torch.randint(0,16,(512,512),device=device,dtype=torch.int64,generator=generator)
    shifts=torch.arange(8,device=device,dtype=torch.int64)*4
    packed=(q.reshape(512,64,8)<<shifts).sum(-1).to(torch.int32)
    scales=(torch.randint(1,128,(512,16),device=device,generator=generator).float()/1024).to(torch.bfloat16)
    A=torch.randn((32,512),device=device,dtype=torch.float32,generator=generator)/32
    B=torch.randn((512,32),device=device,dtype=torch.float32,generator=generator)/32
    # Replay the old M1 draw consumption; those native numeric controls are reused, not re-run.
    unused_X=(torch.randn((1,512),device=device,generator=generator)/4).to(torch.bfloat16)
    unused_G=(torch.randn((1,512),device=device,generator=generator)/8).to(torch.bfloat16)
    X=(torch.randn((17,512),device=device,generator=generator)/4).to(torch.bfloat16)
    G=(torch.randn((17,512),device=device,generator=generator)/8).to(torch.bfloat16)
    return [packed,scales,A,B,X,G]

def run(args):
    rank=int(os.environ['RANK']);plan=json.loads(args.plan.read_text());started=time.monotonic()
    assert sha(args.plan)==os.environ['BASELINE32K_FABRIC_PLAN_SHA256']
    validate(plan,rank,pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip(),time.time())
    assert os.environ['WORLD_SIZE']==os.environ['LOCAL_WORLD_SIZE']=='4' and os.environ['LOCAL_RANK']==str(rank)
    assert os.environ['CUDA_VISIBLE_DEVICES']==','.join(UUIDS) and set(os.sched_getaffinity(0))==set(plan['CPU_ids']) and len(plan['CPU_ids'])==4
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    assert os.environ['NCCL_DEBUG']=='INFO' and os.environ['NCCL_DEBUG_SUBSYS']=='INIT,GRAPH,P2P'
    assert os.environ['NCCL_DEBUG_FILE']==str(args.output/'nccl.%h.%p.log')
    assert os.environ['NCCL_P2P_LEVEL']=='PHB' and os.environ['NCCL_SHM_DISABLE']=='1'
    assert not any(k in os.environ for k in ('NCCL_P2P_DISABLE','NCCL_IGNORE_DISABLED_P2P','NCCL_ALGO','NCCL_PROTO'))
    assert sha(args.original)==ORIGINAL_SHA and plan['worker_sha256']==sha(__file__)
    assert DIRECT_GUARD_SHA is not None,'HELD: exact source-frozen direct-before-payload guard dependency'
    assert sha(args.direct_guard)==plan['direct_guard_sha256']==DIRECT_GUARD_SHA
    assert sha(args.basis)==plan['qualified_single_GPU_readout_sha256']==BASIS_SHA
    basis=json.loads(args.basis.read_text())
    assert basis['source_launch_admission_joined'] and basis['consumer_closed_and_removed']
    assert basis['qualification']['canonical_TinyGEMM_representation'] and basis['qualification']['native_and_single_GPU_shard_FW_BW']
    assert basis['representation_count']==9 and basis['passing_numeric_sets']==18 and basis['cases']==6 and basis['coordinate_outliers']==0
    assert basis['SM']==[8,9] and basis['nonzero_B_and_exact_zero_B']
    args.output.mkdir(exist_ok=True);target=args.output/('rank'+str(rank)+'.json');assert not target.exists()
    report=dict(schema=1,rank=rank,closed=False,passed=False,cases=[],representation=[],collectives=[],
        physical_GPUs=PHYSICAL,UUIDs=UUIDS,boot_id=plan['boot_id'],transport_qualified=None,
        precision='NCCL BF16 SUM for rounded Y/dX partials; FP32 SUM for LoRA gradients/logical norm. New reduction order, old FP32 oracle/limits unchanged.',
        scope='Synthetic M17/r32 actual four-rank operation with explicit manual VJPs, not collective autograd/model/optimizer/quality qualification.')
    dist=None;initialized=False
    try:
        import torch,torch.distributed as dist
        assert torch.__version__==basis['actual_torch']
        torch.set_num_threads(1);torch.cuda.set_device(rank);device=torch.device('cuda',rank)
        props=torch.cuda.get_device_properties(rank)
        assert torch.cuda.device_count()==4 and str(props.uuid).removeprefix('GPU-').lower()==UUIDS[rank].removeprefix('GPU-').lower()
        assert (props.major,props.minor)==SMS[rank]
        report.update(actual_UUID=str(props.uuid),SM=[props.major,props.minor],torch_version=torch.__version__,peer_capability={str(i):bool(torch.cuda.can_device_access_peer(rank,i)) for i in range(4) if i!=rank})
        assert all(report['peer_capability'].values())
        torch.backends.cuda.matmul.allow_tf32=False;os.environ['UNSLOTH_INT4_LAYOUT']='tinygemm'
        guard_spec=importlib.util.spec_from_file_location('source_bound_direct_guard',args.direct_guard)
        guard=importlib.util.module_from_spec(guard_spec);guard_spec.loader.exec_module(guard)
        cursor=guard.direct_log_start(rank)
        spec=importlib.util.spec_from_file_location('qualified_original_operation',args.original);original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
        kernel,native=original.private_native(args.native_kernel,args.native_model)
        dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=20));initialized=True
        assert dist.get_rank()==rank and dist.get_world_size()==4
        report['direct_before_payload']=guard.direct_route_gate(torch,dist,rank,4,cursor,report)
        dist.barrier()  # A failed rank cannot leave another rank admitting payload before this join.
        packed,scales,A,B,X,G=generate_replay(torch,rank,device)
        for label,value in zip(('canonical_words','scales','A','B','X_M17','G_M17'),(packed,scales,A,B,X,G)):
            dist.broadcast(value,src=PRODUCER);report['collectives'].append(dict(operation='broadcast',source_rank=PRODUCER,label=label,dtype=str(value.dtype),shape=list(value.shape)))
        words=packed.to(torch.int64);shift=torch.arange(8,device=device,dtype=torch.int64)*4
        q=((words[...,None]>>shift)&15).reshape(512,512).float()-8
        W=(q*scales.repeat_interleave(32,1).float()).to(torch.bfloat16)
        full=original.module_from_view(torch,native,packed,scales,512,512)
        lo,hi=original.boundaries(512,512,'column')[rank]
        column=original.module_from_view(torch,native,packed[lo:hi],scales[lo:hi],128,512)
        lo,hi=original.boundaries(512,512,'row')[rank]
        row=original.module_from_view(torch,native,packed[:,lo//8:hi//8],scales[:,lo//32:hi//32],512,128)
        for style,module,expected in [('native',full,W),('column',column,W[rank*128:(rank+1)*128]),('row',row,W[:,rank*128:(rank+1)*128])]:
            assert torch.equal(module.dequantize_weight(),expected)
            module.weight_packed=torch.nn.Parameter(module.weight_packed.clone().contiguous(),requires_grad=False)
            module.__dict__.pop('_int4_quant_state',None);qs=module.quant_state
            assert qs._launch is None and qs._fast is None and qs.layout is None
            assert kernel.int4_repack_(module.weight_packed,qs)=='tinygemm' and torch.equal(module.dequantize_weight(),expected)
            report['representation'].append(dict(style=style,shape=list(qs.shape),layout=qs.layout,training=qs.training,exact_canonical_and_repacked_BF16=True))
        for zero_B in (False,True):
            assert time.monotonic()-started<110,'Internal cost reserve'
            b=torch.zeros_like(B) if zero_B else B;reference,absolute=original.scalar_reference(torch,X,W,A,b,G)
            results={};values=original.evaluate(torch,[full],'native',X,A,b,G)
            for style,module in [('native',full),('column',column),('row',row)]:
                if style!='native':values,norm=distributed_vjp(torch,dist,original,module,style,rank,X,A,b,G,report['collectives'])
                else:norm=(values['dA'].float().square().sum()+values['dB'].float().square().sum()).sqrt()
                metrics={name:original.screen(torch,values[name],reference[name],absolute[name],original.TOLS[style][name]) for name in original.TOLS[style]}
                refnorm=(reference['dA'].square().sum()+reference['dB'].square().sum()).sqrt();norm_error=float(((norm-refnorm).abs()/refnorm.clamp_min(1e-30)).item())
                structural=not zero_B or bool((values['dA']==0).all().item());nonvacuous=bool((values['dB']!=0).any().item())
                results[style]=dict(metrics=metrics,norm_relative_error=norm_error,logical_norm_once=float(norm.item()),zero_B_A_gradient_exact=structural,B_gradient_nonzero=nonvacuous,passed=all(v['passed'] for v in metrics.values()) and norm_error<=.02 and structural and nonvacuous)
                del values
            report['cases'].append(dict(M=17,zero_B=zero_B,results=results,passed=all(v['passed'] for v in results.values())))
            assert torch.cuda.max_memory_allocated()<=2*2**30
        assert all(p.grad is None for module in (full,column,row) for p in module.parameters())
        report.update(passed=len(report['cases'])==2 and len(report['representation'])==3 and all(c['passed'] for c in report['cases']),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),nccl_version=list(torch.cuda.nccl.version()),tolerances=original.TOLS,
            input_origin='GPU3/rank1 source-bound seed/draw replay broadcast over CUDA; historical payload hash absent, all current implementations share the same received represented inputs.')
        report['direct_after_payload']=guard.direct_route_gate(torch,dist,rank,4,cursor)
    except BaseException as error:
        report.update(error=type(error).__name__+': '+str(error)[:4096],traceback=traceback.format_exc()[-8192:])
    finally:
        if initialized:
            try:
                dist.destroy_process_group()
                report['direct_after_destroy']=guard.read_direct_segment(cursor)
            except BaseException as error:report.update(passed=False,cleanup_error=str(error)[:2048])
        report.update(closed=True,seconds=time.monotonic()-started,worker_sha256=sha(__file__),original_operation_sha256=ORIGINAL_SHA)
        raw=json.dumps(report,indent=2)+'\n';assert len(raw.encode())<=2**20;target.write_text(raw)
    return 0 if report['passed'] else 1

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true')
    for field in ('plan','output','original','native-kernel','native-model','basis','direct-guard'):p.add_argument('--'+field,type=pathlib.Path)
    args=p.parse_args()
    if args.run:
        assert args.plan and args.output and args.original and args.native_kernel and args.native_model and args.basis and args.direct_guard
        raise SystemExit(run(args))
    print('{"default_off":true,"framework_GPU_Docker_queue_calls":0}')
