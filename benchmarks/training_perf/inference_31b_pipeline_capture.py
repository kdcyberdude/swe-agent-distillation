"""Observe original PP stage outputs after native execute_model, outside graphs."""
from functools import wraps
import hashlib
import inspect
import json
from pathlib import Path
from types import MethodType

import inference_31b_first_sample_capture as head


def first_tokens(batch,rows,seen):
    n=batch.num_reqs; starts=batch.query_start_loc_np.tolist()[:n+1]
    if not 0<n<=6 or len(batch.req_ids)!=n or len(set(batch.req_ids))!=n or len(starts)!=n+1:
        raise ValueError('Invalid native query row map')
    scheduled=batch.num_scheduled_tokens.tolist()
    if starts[0]!=0 or starts[-1]>rows or any(starts[i+1]-starts[i]!=scheduled[i] for i in range(n)):
        raise ValueError('Native query rows differ from scheduled requests')
    selected=[]
    for i,req in enumerate(batch.req_ids):
        if req in seen or not bool(batch.is_prefilling_np[i]):continue
        computed=int(batch.num_computed_prefill_tokens_np[i]);prompt=int(batch.prefill_len_np[i])
        if computed+scheduled[i]<prompt:continue
        if not 0<=computed<prompt or not 0<scheduled[i]<=1024:raise ValueError('Invalid completed prefill')
        selected.append(dict(request_id=req,request_index=i,query_row=int(starts[i]+prompt-computed-1),
            computed_prefill_tokens=computed,prompt_tokens=prompt,scheduled_queries=scheduled[i]))
    return selected


def install(runner,rank,directory,*,phase_reader=None,writer=None):
    import torch
    if not 0<=rank<6 or hasattr(runner,'_pipeline_capture'):raise ValueError('Invalid/duplicate stage capture')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    state=dict(seen={p:set() for p in head.PHASES},records=[])
    native=runner.execute_model;signature=inspect.signature(native)
    read_phase=phase_reader or (lambda:json.loads(head.MODE.read_text())['phase'])
    def write(tensors,path):
        from safetensors.torch import save_file
        save_file(tensors,path)
        with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
    write=writer or write
    @wraps(native)
    def observed(self,*args,**kwargs):
        bound=signature.bind(*args,**kwargs)
        value=native(*args,**kwargs)
        phase=read_phase();schedule=bound.arguments['scheduler_output']
        if phase not in head.PHASES or bound.arguments.get('dummy_run',False) or schedule.total_num_scheduled_tokens==0:
            return value
        current=self.execute_model_state;batch=current.input_batch
        tensor=current.hidden_states if rank==5 else value.tensors['hidden_states']
        if tensor.dtype!=torch.bfloat16 or tensor.ndim!=2 or tensor.shape[1]!=5376:
            raise ValueError('Native stage BF16 hidden-state geometry differs')
        selected=first_tokens(batch,len(tensor),state['seen'][phase])
        if not selected:return value
        if len(state['seen'][phase])+len(selected)>6:raise ValueError('More than six original stage requests')
        indices=[r['query_row'] for r in selected]
        tensors=dict(hidden_states=tensor[indices].detach().to('cpu',copy=True).contiguous(),
            positions=batch.positions[...,indices].detach().to('cpu',copy=True).contiguous())
        if rank==0:tensors['input_ids']=batch.input_ids[indices].detach().to('cpu',copy=True).contiguous()
        if not bool(torch.isfinite(tensors['hidden_states']).all()):raise ValueError('Nonfinite native stage capture')
        name=f'{phase}_{len(state["records"]):02d}.safetensors';digest=write(tensors,directory/name)
        record=dict(rank=rank,phase=phase,file=name,sha256=digest,rows=selected,
            output_shape=list(tensor.shape),request_ids=list(batch.req_ids),
            query_start_loc=batch.query_start_loc_np.tolist(),scheduled_queries=batch.num_scheduled_tokens.tolist())
        with (directory/'records.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        state['records'].append(record);state['seen'][phase].update(r['request_id'] for r in selected)
        return value
    runner.execute_model=MethodType(observed,runner)
    state.update(native=native,directory=directory)
    runner._pipeline_capture=state
    return dict(rank=rank,native_execute_module=native.__module__,
        native_execute_source_sha256=hashlib.sha256(inspect.getsource(native).encode()).hexdigest(),
        native_output_returned_unmodified=True,hook='after execute_model; native execute_model_state.input_batch')


def finish(runner):
    state=runner._pipeline_capture;runner.execute_model=state['native']
    result=dict(counts={p:len(ids) for p,ids in state['seen'].items()},records=state['records'],native_execute_restored=True)
    (state['directory']/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    del runner._pipeline_capture
    return result


class PipelineCaptureWitness(head.FirstSampleCaptureWitness):
    def gemma31b_first_sample_capture(self,stop=False):
        if stop:stage=finish(self.model_runner)
        else:stage=install(self.model_runner,self.rank,f'/kaggle/working/pipeline_capture/rank{self.rank}')
        result=super().gemma31b_first_sample_capture(stop=stop)
        return dict(result,pipeline_stage=stage)
