"""Retain actual31B global attention BF16 KV and selected native query rows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def install(model, tokens, rows):
    import torch
    matches = [(n,m) for n,m in model.named_modules() if n.endswith('.layers.5.self_attn.attn')]
    if len(matches) != 1: raise ValueError('Require exactly the first native global layer5')
    name,module = matches[0]; impl = module.impl
    if (impl.num_heads,impl.num_kv_heads,impl.head_size,tuple(impl.sliding_window)) != (32,4,512,(-1,-1)):
        raise ValueError('Native31B global attention geometry differs')
    if not 8193 <= tokens < 32768 or rows != sorted(set(rows)) or not rows or min(rows) < 0 or max(rows) >= tokens:
        raise ValueError('Require bounded original prompt and unique represented query rows')
    state = dict(tokens=tokens,rows=rows,offset=0,q=[],k=[],v=[],output=[],query_rows=[],handles=[],
        metadata=dict(name=name,num_heads=32,num_kv_heads=4,head_size=512,scale=impl.scale,
            sliding_window=list(impl.sliding_window),logits_soft_cap=impl.logits_soft_cap))
    def before(module,args):
        if state['offset'] == tokens: return
        if len(args) != 3 or any(x is None or x.dtype != torch.bfloat16 or x.ndim != 2 for x in args):
            raise ValueError('Require actual BF16 Q/K/V before native attention')
        q,k,v = args; n = len(q); start = state['offset']
        if not 0 < n <= 1024 or start+n > tokens or q.shape != (n,16384) or k.shape != v.shape or k.shape != (n,2048):
            raise ValueError('Unexpected or padded native attention chunk')
        selected = [r-start for r in rows if start <= r < start+n]
        state['selected'] = selected
        state['query_rows'].extend(start+i for i in selected)
        for part,x in (('k',k),('v',v)):
            state[part].append(x.detach().to('cpu',copy=True).contiguous())
        if selected: state['q'].append(q[selected].detach().to('cpu',copy=True).contiguous())
        state['offset'] += n
    def after(module,args,value):
        if 'selected' not in state: return
        selected = state.pop('selected')
        if selected:
            if value.dtype != torch.bfloat16 or value.shape != args[0].shape:
                raise ValueError('Native attention output geometry/precision differs')
            state['output'].append(value[selected].detach().to('cpu',copy=True).contiguous())
    state['handles'] = [module.register_forward_pre_hook(before),module.register_forward_hook(after)]
    model._global_capture = state
    return state['metadata']


def export(model, directory):
    import torch
    from safetensors.torch import save_file
    state = model._global_capture
    if state['offset'] != state['tokens'] or state['query_rows'] != state['rows'] or 'selected' in state:
        raise ValueError('Incomplete original31B prompt/query capture')
    tensors = {part:torch.cat(state[part]) for part in ('q','k','v','output')}
    tensors['rows'] = torch.tensor(state['rows'],dtype=torch.int64)
    if len(tensors['q']) != len(state['rows']) or len(tensors['output']) != len(state['rows']):
        raise ValueError('Incomplete selected native outputs')
    for handle in state['handles']: handle.remove()
    directory = Path(directory); directory.mkdir(exist_ok=False)
    path = directory/'global_attention.safetensors'; save_file(tensors,path)
    result = dict(metadata=state['metadata'],tokens=state['tokens'],rows=state['rows'],tensor_sha256=sha(path),
        tensors={name:dict(shape=list(x.shape),dtype=str(x.dtype)) for name,x in tensors.items()},
        scope='Actual31B native eager first global layer5 post-norm/RoPE inputs. All fresh-prefix KV, selected query/output rows; no proxy replication. Capture only, not a quality or speed result.')
    del model._global_capture
    return result


class CaptureWorkerExtension:
    def install_31b_global_capture(self,tokens,rows):
        if self.rank != 0: return dict(rank=self.rank,capture=False)
        return dict(rank=0,capture=True,runner_module=type(self.model_runner).__module__,
            metadata=install(self.model_runner.get_model(),tokens,rows))

    def export_31b_global_capture(self,directory):
        if self.rank != 0: return dict(rank=self.rank,capture=False)
        return dict(rank=0,capture=True,**export(self.model_runner.get_model(),directory))


def worker(spec):
    import torch
    from vllm import LLM,SamplingParams
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == spec['serving_gpu_uuids']
    assert sha('/model/config.json') == spec['model_config_sha256']
    assert Path('/model/model.safetensors').stat().st_size == spec['model_weight_bytes']
    assert sha('/input.json') == spec['input_sha256']
    selected = json.loads(Path('/input.json').read_text())
    assert set(selected) == {'dataset','index','prompt_token_ids'}
    tokens = len(selected['prompt_token_ids'])
    rows = sorted(set(range(tokens-64,tokens)) | {r for n in (18,32,33,257,8193) for r in range(n-5,n)})
    llm = LLM(model='/model',dtype='bfloat16',quantization='compressed-tensors',seed=42,
        tensor_parallel_size=1,pipeline_parallel_size=6,max_model_len=32768,
        max_num_seqs=1,max_num_batched_tokens=1024,gpu_memory_utilization=.8,
        language_model_only=True,enable_chunked_prefill=True,enable_prefix_caching=False,
        enforce_eager=True,skip_tokenizer_init=True,async_scheduling=False,
        attention_config=dict(backend='TRITON_ATTN'),
        worker_extension_cls='inference_31b_attention_capture.CaptureWorkerExtension')
    try:
        installed = llm.collective_rpc('install_31b_global_capture',args=(tokens,rows))
        assert len(installed) == 6 and sum(r['capture'] for r in installed) == 1
        replies = llm.generate([dict(prompt_token_ids=selected['prompt_token_ids'])],
            SamplingParams(temperature=0.,seed=42,max_tokens=1),use_tqdm=False)
        assert len(replies) == 1 and replies[0].prompt_token_ids == selected['prompt_token_ids']
        captured = llm.collective_rpc('export_31b_global_capture',args=('/work/capture',))
        assert len(captured) == 6 and sum(r['capture'] for r in captured) == 1
        result = dict(completed=True,captures=captured,installed=installed,
            prompt_tokens=tokens,output_token_ids=replies[0].outputs[0].token_ids,
            eager=True,MTP=False,checkpoint_quantization_preserved=True,torch_version=torch.__version__,
            model_config_sha256=spec['model_config_sha256'],input_sha256=spec['input_sha256'],
            scope='One native31B natural retrieval prompt; no assistant, actor, grader or verifier. Original QAT/BF16 weights and native eager operations/TP1PP6 partition; all KV and selected query/output rows retained. Eager/noMTP capture is distinct from current compiledMTP serving and earns no speed/quality/MFU claim.')
        Path('/work/manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    finally: llm.llm_engine.engine_core.shutdown(timeout=10)


def run(spec,output):
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == UUIDS
    assert all(sha(p) == digest for p,digest in spec['source_sha256'].items())
    work = Path(spec['work']); assert work.is_relative_to('/alex/gemma_swe_artifacts')
    output.mkdir(parents=True,exist_ok=False); work.mkdir(exist_ok=False); (work/'tmp').mkdir()
    argv = ['docker','run','--rm','--name',spec['container'],'--network=none',
        '--gpus','"device='+','.join(UUIDS)+'"','--cpus=16','--memory=64g','--memory-swap=64g',
        '--cpuset-cpus',','.join(map(str,sorted(os.sched_getaffinity(0)))),'--shm-size=4g','--pids-limit=1024',
        '--mount',f'type=bind,src={spec["model"]},dst=/model,readonly',
        '--mount',f'type=bind,src={spec["input"]},dst=/input.json,readonly',
        '--mount',f'type=bind,src={spec["spec_path"]},dst=/spec.json,readonly',
        '--mount',f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount',f'type=bind,src={work},dst=/work','--workdir=/work']
    env = dict(CUDA_VISIBLE_DEVICES=','.join(UUIDS),PYTHONPATH='/code',PYTHONDONTWRITEBYTECODE='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MAX_JOBS='1',
        TORCHINDUCTOR_COMPILE_THREADS='1',VLLM_PP_LAYER_PARTITION='12,12,8,9,7,12',
        TORCHINDUCTOR_DETERMINISTIC='0',TORCHINDUCTOR_BATCH_INVARIANT='0',VLLM_BATCH_INVARIANT='0',
        TORCHINDUCTOR_EMULATE_PRECISION_CASTS='1',TMPDIR='/work/tmp',XDG_CACHE_HOME='/work/cache',
        VLLM_CACHE_ROOT='/work/cache/vllm',TORCHINDUCTOR_CACHE_DIR='/work/cache/inductor',
        TRITON_CACHE_DIR='/work/cache/triton',CUDA_CACHE_PATH='/work/cache/cuda')
    for key,value in env.items(): argv += ['-e',key+'='+value]
    argv += ['--entrypoint=/usr/bin/python3',IMAGE,'-B','/code/'+Path(__file__).name,'--worker','--spec=/spec.json']
    (output/'launch.json').write_text(json.dumps(dict(command=argv,spec=spec),indent=2)+'\n')
    def stop(signum,frame): raise KeyboardInterrupt('Capture stopped by queue')
    previous = signal.signal(signal.SIGTERM,stop)
    try:
        with (output/'capture.log').open('x') as log:
            subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=540)
        result = json.loads((work/'manifest.json').read_text()); assert result['completed']
        (output/'completion.json').write_text(json.dumps(result,indent=2)+'\n')
    finally:
        subprocess.run(['docker','rm','-f',spec['container']],capture_output=True,timeout=20)
        signal.signal(signal.SIGTERM,previous)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path,required=True); parser.add_argument('--output',type=Path)
    args = parser.parse_args(); spec = json.loads(args.spec.read_text())
    worker(spec) if args.worker else run(spec,args.output)
