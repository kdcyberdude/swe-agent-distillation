"""Read-only native first-sample hidden/logit capture with real request row maps."""
from functools import wraps
import hashlib
import inspect
import json
from pathlib import Path
from types import MethodType

PHASES = ('serial_before','isolated6')
MODE = Path('/kaggle/working/request_pipeline_mode.json')


def first_rows(batch,total_rows,seen):
    n = batch.num_reqs
    ids = batch.req_ids
    cu = batch.cu_num_logits_np.tolist()
    if not 0 < n <= 6 or len(ids) != n or len(set(ids)) != n or len(cu) < n+1:
        raise ValueError('Invalid native request/logit map')
    cu = cu[:n+1]
    if cu[0] != 0 or not all(a <= b for a,b in zip(cu,cu[1:])) or cu[n] != total_rows:
        raise ValueError('Native sampled-row boundaries differ')
    rows = []
    for i,req in enumerate(ids):
        if req in seen or not bool(batch.is_prefilling_np[i]): continue
        computed = int(batch.num_computed_prefill_tokens_np[i])
        scheduled = int(batch.num_scheduled_tokens[i]); prompt = int(batch.prefill_len_np[i])
        if computed+scheduled < prompt: continue
        if not 0 <= computed < prompt or not 0 < scheduled <= 1024 or cu[i+1]-cu[i] != 1:
            raise ValueError('First completed prefill must have one native sampled row')
        rows.append(dict(request_id=req,request_index=i,logit_row=int(cu[i]),
            computed_prefill_tokens=computed,scheduled_queries=scheduled,prompt_tokens=prompt))
    return rows


def install(runner,directory,*,phase_reader=None,writer=None):
    import torch
    model = runner.get_model()
    if hasattr(runner,'_first_sample_capture'): raise ValueError('Capture already installed')
    directory = Path(directory); directory.mkdir(exist_ok=False)
    state = dict(seen={p:set() for p in PHASES},records=[],batch=None)
    native_sample,native_logits = runner.sample,model.compute_logits
    read_phase = phase_reader or (lambda:json.loads(MODE.read_text())['phase'])
    def write(tensors,path):
        from safetensors.torch import save_file
        save_file(tensors,path)
        with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
    write = writer or write
    @wraps(native_logits)
    def observed_logits(self,hidden_states,*args,**kwargs):
        value = native_logits(hidden_states,*args,**kwargs)
        batch,phase = state['batch'],read_phase()
        if batch is None or phase not in PHASES: return value
        if (hidden_states.dtype != torch.bfloat16 or hidden_states.ndim != 2 or hidden_states.shape[1] != 5376
                or value is None or value.dtype != torch.float32 or value.shape != (len(hidden_states),262144)):
            raise ValueError('Native31B first-sample head geometry/precision differs')
        selected = first_rows(batch,len(hidden_states),state['seen'][phase])
        if not selected: return value
        if len(state['seen'][phase])+len(selected) > 6: raise ValueError('More than six original requests captured')
        indices = [r['logit_row'] for r in selected]
        tensors = dict(hidden_states=hidden_states.detach().to('cpu',copy=True).contiguous(),
            selected_logits=value[indices].detach().to('cpu',copy=True).contiguous())
        if not all(bool(torch.isfinite(t).all()) for t in tensors.values()): raise ValueError('Nonfinite native capture')
        name = f'{phase}_{len(state["records"]):02d}.safetensors'
        digest = write(tensors,directory/name)
        record = dict(phase=phase,rows=selected,file=name,sha256=digest,
            head_input_shape=list(hidden_states.shape),head_output_shape=list(value.shape),
            request_ids=list(batch.req_ids),cu_num_logits=batch.cu_num_logits_np.tolist(),
            scheduled_queries=batch.num_scheduled_tokens.tolist(),
            mixed_request_batch=batch.num_reqs > 1,tensors={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in tensors.items()})
        with (directory/'records.jsonl').open('a') as stream: stream.write(json.dumps(record)+'\n')
        state['records'].append(record); state['seen'][phase].update(r['request_id'] for r in selected)
        # The sampler receives the exact native output object; no logits or
        # hidden-state values, RNG state, row order or sampling choices change.
        return value
    @wraps(native_sample)
    def observed_sample(self,hidden_states,input_batch,grammar_output):
        if state['batch'] is not None: raise ValueError('Nested native target sampler')
        state['batch'] = input_batch
        try: return native_sample(hidden_states,input_batch,grammar_output)
        finally: state['batch'] = None
    model.compute_logits = MethodType(observed_logits,model)
    runner.sample = MethodType(observed_sample,runner)
    state.update(model=model,native_logits=native_logits,native_sample=native_sample,directory=directory)
    runner._first_sample_capture = state
    return dict(model_class=type(model).__name__,native_sample_module=native_sample.__module__,
        native_sample_source_sha256=hashlib.sha256(inspect.getsource(native_sample).encode()).hexdigest(),
        native_logits_source_sha256=hashlib.sha256(inspect.getsource(native_logits).encode()).hexdigest(),
        native_output_returned_unmodified=True)


def finish(runner):
    state = runner._first_sample_capture
    if state['batch'] is not None: raise ValueError('Native sample still active')
    state['model'].compute_logits = state['native_logits']; runner.sample = state['native_sample']
    result = dict(counts={p:len(ids) for p,ids in state['seen'].items()},records=state['records'],
        native_methods_restored=True,scope='Read-only first generated-sample capture. Extra CPU copies/saving synchronize this diagnostic; timing is not a serving performance result.')
    (state['directory']/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    del runner._first_sample_capture
    return result


# Keep geometry helpers importable in CPU tests without importing the server.
try:
    from inference_31b_mtp4_worker import FourDraftWorkerExtension
except ModuleNotFoundError as error:
    if error.name != 'vllm': raise
    FourDraftWorkerExtension = object


class FirstSampleCaptureWitness(FourDraftWorkerExtension):
    def gemma31b_first_sample_capture(self,stop=False):
        if self.rank != 5: return dict(rank=self.rank,capture=False)
        if stop: return dict(rank=5,capture=True,**finish(self.model_runner))
        return dict(rank=5,capture=True,**install(self.model_runner,'/kaggle/working/first_sample_capture'))
