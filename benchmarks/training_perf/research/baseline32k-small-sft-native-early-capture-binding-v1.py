"""Passive native operands/mask archive; capture errors never interrupt backward."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
from pathlib import Path

class CompletedBeforeClip(Exception):
    pass

def tensor_metadata(tensor):
    if tensor is None:return None
    return dict(shape=list(tensor.shape),stride=list(tensor.stride()),dtype=str(tensor.dtype),
        device=str(tensor.device),requires_grad=bool(tensor.requires_grad),identity=id(tensor),version=tensor._version)

def mask_rows(tokens,loss_start,element_bytes):
    maximum=min(32,(2**20-4096)//(tokens*element_bytes))
    priority=[0,511,512,tokens-513,tokens-512,tokens-2,tokens-1,loss_start-1,
        1,255,256,510,513,1023,16383,16384,tokens-511,tokens-257,tokens-256,tokens-255]
    return list(dict.fromkeys(i for i in priority if 0<=i<tokens))[:maximum]

class Capture:
    def __init__(self,torch,plan,output,rank,helper):
        self.torch,self.plan,self.output,self.rank,self.helper=torch,plan,Path(output),rank,helper
        self.cpu={};self.mask_cpu={};self.anchors={};self.errors=[];self.hooks=[]
        self.initial_sha=None;self.repetition=None;self.loss_start=None;self.selected=False
        self.incoming=False;self.producer=None;self.call=None;self.anchor_metadata=None
        self.producing=ContextVar('native_mask_producer',default=False)
        self.preprocess=None;self.calls={};self.archive=None;self.frontier=None;self.restoration_errors=[]

    def error(self,error):
        if len(self.errors)<16:self.errors.append(dict(type=type(error).__name__,message=str(error)[:1024]))
        self.cpu.clear();self.mask_cpu.clear();self.anchors.clear()

    def initial(self,digest):
        self.helper.require(digest==self.plan['baseline']['initial_adapter_sha256'][self.rank],
            'Same fresh initial adapter as retained native/candidate controls')
        self.initial_sha=digest

    def begin(self,repetition,examples):
        self.repetition=repetition
        self.helper.require(repetition==0 and len(examples)==1,'One original document/sweep, no reset/update')
        self.loss_start=examples[0]['loss_start']

    def copy(self,tensor):
        # Never make an extra contiguous GPU allocation or retain a GPU alias.
        return tensor.detach().to('cpu').contiguous()

    def produced(self,mask,args,kwargs):
        if self.rank!=2 or self.errors:return
        try:
            names=['config','inputs_embeds','attention_mask','past_key_values','position_ids',
                'or_mask_function','and_mask_function','block_sequence_ids','layer_idx','allow_is_causal_skip']
            call=dict(zip(names,args));call.update(kwargs);config=call['config']
            positions=call.get('position_ids');position_witness=None
            if positions is not None:
                self.helper.require(0<positions.numel()<=32768,'Bounded actual position vector')
                cpu=self.copy(positions);values=cpu.flatten().tolist()
                position_witness=dict(metadata=tensor_metadata(positions),length=len(values),
                    first=values[0] if values else None,last=values[-1] if values else None,
                    entire_vector_unit_increment=all(b==a+1 for a,b in zip(values,values[1:])),
                    represented_bytes_sha256=hashlib.sha256(cpu.view(self.torch.uint8).numpy().tobytes()).hexdigest())
                del cpu,values
            self.producer=dict(mask=tensor_metadata(mask),input_mask=tensor_metadata(call.get('attention_mask')),
                cache_present=call.get('past_key_values') is not None,position_ids=position_witness,
                config_is_causal=getattr(config,'is_causal',True),window=config.sliding_window,
                implementation=config._attn_implementation,
                overlays_present={k:call.get(k) is not None for k in ('or_mask_function','and_mask_function','block_sequence_ids')},
                preprocess=self.preprocess)
        except BaseException as error:self.error(error)

    def observe(self,module,q,k,v,mask,y,dropout,scale,kwargs):
        try:
            layer=int(module.layer_idx);self.calls[layer]=self.calls.get(layer,0)+1
            if self.rank!=2 or self.errors or self.repetition!=0:return
            if layer==1 and not self.selected:
                self.selected=True
                effective=kwargs.get('is_causal')
                if effective is None:effective=getattr(module,'is_causal',True)
                effective=bool(q.shape[2]>1 and mask is None and effective)
                self.call=dict(layer=layer,rank=self.rank,repetition=self.repetition,
                    inputs={name:tensor_metadata(t) for name,t in [('query',q),('key',k),('value',v),('output',y)]},
                    actual_mask=tensor_metadata(mask),module_is_causal=module.is_causal,
                    explicit_is_causal=kwargs.get('is_causal'),effective_HF_SDPA_is_causal=effective,
                    q_length=q.shape[2],kv_length=k.shape[2],scale=scale,dropout=dropout,
                    module_window=module.sliding_window,passed_window=kwargs.get('sliding_window'),
                    softcap=kwargs.get('softcap'),position_bias_present=kwargs.get('position_bias') is not None,
                    actual_initial_adapter_sha256=self.initial_sha,producer=self.producer)
                self.helper.require(self.initial_sha is not None and q.shape[2]==self.plan['operation']['actual_tokens'][2],
                    'Source-ordered native layer1 after joined fresh checkpoint')
                self.helper.require(sum(t.numel()*t.element_size() for t in (q,k,v,y))+y.numel()*y.element_size()
                    <=self.plan['cost']['fixture_max_bytes'],'Bounded native operands and incoming')
                self.cpu={name:self.copy(t) for name,t in [('query',q),('key',k),('value',v),('output',y)]}
                self.helper.require(mask is not None and mask.ndim==4 and tuple(mask.shape)==(1,1,q.shape[2],k.shape[2]),
                    'Actual four-dimensional native mask is retained, not guessed')
                indices=mask_rows(k.shape[2],self.loss_start,mask.element_size())
                self.mask_cpu={f'query_{i}':self.copy(mask[:,:,i:i+1,:]) for i in indices}
                self.call['actual_mask_row_indices']=indices
                self.call['actual_mask_rows_scope']='Only these full-key rows are archived. Full-mask equivalence remains unknown unless construction/call proof is joined.'
                self.call['producer_object_matches_passed']=bool(self.producer and self.producer['mask']==tensor_metadata(mask))
                def incoming_hook(incoming):
                    if self.errors:return None
                    try:
                        self.helper.require(not self.incoming,'Only one actual original incoming')
                        self.cpu['upstream_gradient']=self.copy(incoming);self.incoming=True
                        self.call['incoming']=tensor_metadata(incoming)
                    except BaseException as error:self.error(error)
                    return None
                self.hooks.append(y.register_hook(incoming_hook))
            elif layer==33 and self.anchor_metadata is None:
                n=q.shape[2];starts=list(dict.fromkeys([0,max(0,n//2-4),n-8]))
                metadata={}
                for name,tensor,axis in [('query',q,2),('key',k,2),('value',v,2),('output',y,1)]:
                    metadata[name]=tensor_metadata(tensor)
                    for start in starts:
                        slices=[slice(None)]*tensor.ndim;slices[axis]=slice(start,start+8)
                        self.anchors[f'{name}_{start}']=self.copy(tensor[tuple(slices)])
                self.anchor_metadata=dict(layer=33,rank=2,repetition=0,token_row_starts=starts,
                    rows_per_slice=8,tensors=metadata,initial_adapter_sha256=self.initial_sha,
                    counterpart=self.plan['retained_candidate33'],scope='Sampled primal correspondence, not first-divergence/full-tensor evidence')
        except BaseException as error:self.error(error)

    @contextmanager
    def binding(self,gemma,masking):
        registry=gemma.ALL_ATTENTION_FUNCTIONS;original=registry['sdpa']
        producer=gemma.create_sliding_window_causal_mask;preprocess=masking._preprocess_mask_arguments
        self.helper.require('sdpa' not in registry._local_mapping and
            original.__module__=='transformers.integrations.sdpa_attention','Unmodified original SDPA registry')
        def prepared(*args,**kwargs):
            result=preprocess(*args,**kwargs)
            if self.rank==2 and self.producing.get() and not self.errors:
                try:
                    early,input_mask,packed,q,k,qo,ko=result
                    self.preprocess=dict(early_exit=early,input_mask=tensor_metadata(input_mask),
                        packed_sequence_present=packed is not None,q_length=q,kv_length=k,q_offset=qo,kv_offset=ko)
                except BaseException as error:self.error(error)
            return result
        def produced(*args,**kwargs):
            token=self.producing.set(True)
            try:result=producer(*args,**kwargs)
            finally:self.producing.reset(token)
            self.produced(result,args,kwargs);return result
        def forward(module,q,k,v,mask,dropout=0.0,scaling=None,**kwargs):
            result=original(module,q,k,v,mask,dropout=dropout,scaling=scaling,**kwargs)
            # Native exceptions propagate unchanged; only owned archive errors fail open.
            self.observe(module,q,k,v,mask,result[0],dropout,scaling,kwargs)
            return result
        registry['sdpa']=forward;gemma.create_sliding_window_causal_mask=produced;masking._preprocess_mask_arguments=prepared
        try:yield
        finally:
            for obj,name,expected,restore in [(gemma,'create_sliding_window_causal_mask',produced,producer),
                (masking,'_preprocess_mask_arguments',prepared,preprocess)]:
                if getattr(obj,name) is not expected:self.restoration_errors.append(name+' changed')
                setattr(obj,name,restore)
            if registry['sdpa'] is not forward:self.restoration_errors.append('sdpa changed')
            del registry['sdpa']
            for hook in self.hooks:hook.remove()
            self.hooks.clear()

    def archive_cpu(self):
        if self.rank!=2 or self.errors:return
        try:
            self.helper.require(self.selected and self.incoming and self.anchor_metadata is not None,
                'Actual native layer1 incoming and native33 primal anchors')
            from safetensors.torch import save_file
            directory=self.output/'native-early';directory.mkdir(exist_ok=False);files={}
            for name,tensors,cap in [('operands',self.cpu,self.plan['cost']['fixture_max_bytes']),
                ('mask-rows',self.mask_cpu,self.plan['cost']['mask_max_bytes']),
                ('anchors',self.anchors,self.plan['cost']['anchors_max_bytes'])]:
                self.helper.require(sum(t.numel()*t.element_size() for t in tensors.values())<=cap,
                    'Actual '+name+' archive byte cap')
                path=directory/(name+'.safetensors');save_file(tensors,str(path))
                self.helper.require(path.stat().st_size<=cap,'Archive includes header inside '+name+' cap')
                files[name]=dict(path=str(path),bytes=path.stat().st_size,sha256=self.helper.sha(path))
            self.archive=dict(files=files,layer1=self.call,layer33=self.anchor_metadata,
                inputs=self.plan['inputs'],inputs_sha256=self.plan['inputs_sha256'],
                source_sha256=self.plan['source_sha256'],original_native_math=True,
                actual_mask_full_equivalence='UNKNOWN',candidate_rerun=False,optimizer_steps=0,MFU=None,
                incoming_finite=bool(self.torch.isfinite(self.cpu['upstream_gradient']).all()),
                incoming_nonzero=bool(self.cpu['upstream_gradient'].ne(0).any()))
            self.helper.write(directory/'metadata.json',self.archive)
        except BaseException as error:self.error(error)
        finally:self.cpu.clear();self.mask_cpu.clear();self.anchors.clear()

    def finish(self,parameters,names,gradient_sha,norm,losses,world,initial_sha,current_sha):
        dist=self.torch.distributed
        self.helper.require(world==6 and len(parameters)==len(names)==100 and self.repetition==0,
            'Actual original six-rank all100 preclip frontier')
        self.helper.require(initial_sha==current_sha==self.initial_sha,'No adapter reset/clip/update occurred')
        dist.barrier();self.torch.cuda.synchronize()
        # Only now perform fallible disk serialization, after every original collective completed.
        self.archive_cpu()
        row=dict(rank=self.rank,rows=[dict(repetition=0,preclip=True,optimizer_step=0,
            gradient_sha256=gradient_sha,finite_gradient_count=100,adapter_grad_norm=norm,
            global_loss_contribution=sum(losses)/world,initial_adapter_sha256=initial_sha)],
            capture_errors=self.errors,capture_complete=self.rank!=2 or self.archive is not None,
            original_native_full_forward_backward_complete=True,clip_calls=0,Adam_calls=0,reset_copies=0)
        gathered=[None]*world;dist.all_gather_object(gathered,row);dist.barrier()
        self.frontier=dict(row,all6_preclip_frontier_complete=all(item['original_native_full_forward_backward_complete']
            and item['rows'][0]['finite_gradient_count']==100 for item in gathered),all6_capture_status=gathered)
        raise CompletedBeforeClip()

    def publish(self,cleanup):
        self.helper.require(self.frontier is not None,'Only the joined original frontier produces a result')
        result=dict(self.frontier,cleanup_complete=cleanup,restoration_errors=self.restoration_errors,
            native_calls_by_layer=self.calls,scope='Native operand diagnostic only; no Adam/reset/quality/performance qualification',
            useful_MFU=None,numerical_qualified=False,quality_qualified=False)
        self.helper.write(self.output/f'rank{self.rank}.json',result)
