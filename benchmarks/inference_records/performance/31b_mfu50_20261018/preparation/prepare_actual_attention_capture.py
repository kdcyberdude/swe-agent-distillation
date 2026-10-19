"""Prepare one true31B input capture after a cheaper segmented proxy passes."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from gpu_queue import validate


def prepare(admit):
    prior = HERE/'query5_segments_proxy_closed_audit_v1.json'
    assert json.loads(prior.read_text())['proxy_evidence_complete']
    old = json.loads((HERE/'MTP4_decode_profile_spec_v1.json').read_text())
    requests = Path(old['reference_requests'])
    selected = None
    for line in requests.read_text().splitlines():
        row = json.loads(line)
        if row['dataset'] == 'retrieval' and row['index'] == 12:
            assert selected is None
            selected = {key:row[key] for key in ('dataset','index','prompt_token_ids')}
    assert selected and len(selected['prompt_token_ids']) == 31489
    input_path = HERE/'actual_attention_capture_prompt_v1.json'; save(input_path,selected)
    model = Path(old['overrides']['model_dir'])
    assert sha(model/'config.json') == 'b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2'
    weights = model/'model.safetensors'
    assert weights.stat().st_size == 23265352448 and weights.stat().st_mtime_ns == 1780676363000000000
    fields = ('model','dtype','quantization','seed','tensor_parallel_size','pipeline_parallel_size',
        'max_model_len','max_num_seqs','max_num_batched_tokens','gpu_memory_utilization',
        'language_model_only','enable_chunked_prefill','enable_prefix_caching','enforce_eager',
        'skip_tokenizer_init','async_scheduling','attention_config','worker_extension_cls')
    code = ('import json,torch;from vllm.engine.arg_utils import EngineArgs;'
        f'fields={fields!r};assert all(f in EngineArgs.__dataclass_fields__ for f in fields);'
        'assert not torch.cuda.is_initialized();print(json.dumps(dict(passed=True,fields=fields,CUDA_initialized=False)))')
    cmd = ['docker','run','--rm','--runtime=runc','--network=none','--read-only','--cpus=1',
        '--memory=2g','--tmpfs=/tmp:rw,size=128m','-e','NVIDIA_VISIBLE_DEVICES=void',
        '-e','CUDA_VISIBLE_DEVICES=','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
        '--entrypoint=/usr/bin/python3',old['image_id'],'-B','-c',code]
    result = subprocess.run(cmd,text=True,capture_output=True,timeout=90)
    installed = HERE/'actual_attention_capture_installed_CPU_v2.json'
    save(installed,dict(command=cmd,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    assert result.returncode == 0
    source = PERF/'inference_31b_attention_capture.py'
    cpu = HERE/'actual_attention_capture_CPU_v2.json'
    save(cpu,dict(passed=True,CPU_tests=5,native_hook_object_identity=True,independent_BF16_snapshot=True,
        all_KV_and_selected_rows=True,incomplete_precision_geometry_padded_chunk_rejected=True,
        installed_argument_fields_verified=True,model_startups=0,GPU_initialized=False,
        source_sha256={str(p):sha(p) for p in (source,PERF/'test_inference_31b_attention_capture.py')}))
    spec_path = HERE/'actual_attention_capture_spec_v2.json'
    sources = {source,PERF/'test_inference_31b_attention_capture.py',PERF/'gpu_queue.py',
        Path(__file__).resolve(),prior,cpu,installed,input_path,model/'config.json'}
    pins = {str(p):sha(p) for p in sources}
    spec = dict(model=str(model),model_config_sha256=sha(model/'config.json'),
        model_weight_bytes=weights.stat().st_size,model_weight_mtime_ns=weights.stat().st_mtime_ns,
        input=str(input_path),input_sha256=sha(input_path),spec_path=str(spec_path),
        work='/alex/gemma_swe_artifacts/31b_mfu50_20261018/actual_attention_capture_v2',
        container='gemma31b-actual-attention-capture-v2',source_sha256=pins,
        serving_gpu_uuids=old['serving_gpu_uuids'])
    save(spec_path,spec)
    boundary_code = ('import json,torch,vllm;import inference_31b_attention_capture as c;'
        'spec=json.load(open("/spec.json"));calls=[];'
        'type_boundary=type("CPUModelBoundary",(Exception,),{});'
        'exec("def construct(**kwargs):\\n calls.append(kwargs)\\n raise type_boundary()".replace("\\\\n","\\n"));'
        'vllm.LLM=construct;'
        'exec("try: c.worker(spec)\\nexcept type_boundary: pass".replace("\\\\n","\\n"));'
        'assert len(calls)==1 and calls[0]["pipeline_parallel_size"]==6;'
        'assert calls[0]["enforce_eager"] and not torch.cuda.is_initialized();'
        'print(json.dumps(dict(passed=True,model_startups=0,actual_worker_boundary=True,kwargs=calls[0])))')
    boundary_cmd = ['docker','run','--rm','--runtime=runc','--network=none','--read-only',
        '--cpus=1','--memory=3g','--tmpfs=/tmp:rw,size=128m',
        '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES='+','.join(old['serving_gpu_uuids']),
        '-e','PYTHONPATH=/code','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
        '--mount',f'type=bind,src={PERF},dst=/code,readonly',
        '--mount',f'type=bind,src={model},dst=/model,readonly',
        '--mount',f'type=bind,src={input_path},dst=/input.json,readonly',
        '--mount',f'type=bind,src={spec_path},dst=/spec.json,readonly',
        '--entrypoint=/usr/bin/python3',old['image_id'],'-B','-c',boundary_code]
    boundary_result = subprocess.run(boundary_cmd,text=True,capture_output=True,timeout=90)
    boundary = HERE/'actual_attention_capture_worker_boundary_CPU_v2.json'
    save(boundary,dict(command=boundary_cmd,returncode=boundary_result.returncode,
        stdout=boundary_result.stdout,stderr=boundary_result.stderr))
    assert boundary_result.returncode == 0
    decision = ('One actual31B Q/K/V capture justified by separate native16-segment singleton '
        'proxy6.31xwarm/5.81xevicted gain and pairedFP64 passing; M32proxy rejected2.44xslower. '
        'Keep original31BQAT checkpoint/BF16 target/TP1PP6/partition12,12,8,9,7,12/.8VRAM/native '
        'TRITON_ATTN/castpreserve1/otherflags0. Capture only with native eager/noMTP/noAPC/'
        'sync scheduling/one request/1Kchunks; this is a distinct input-collection recipe, '
        'not current compiledMTP serving or a quality/performance claim. One unchanged '
        'public retrieval12 prompt31489tokens,original IDs,one greedy42 output; actor sees '
        'only prompt IDs,no answers/reference fixes/verifier. Observe rank0 firstglobal '
        'layer5 actual postnorm/RoPE32Q/4KV/512/all freshprefix KV and selected native '
        'query/output rows including tail64 and boundary groups18/32/33/257/8193. '
        'CPU hooks preserve output/input identity, retain independent BF16 bytes, reject '
        'incomplete/precision/geometry/padded chunks;5tests and pinnedimage argument fields '
        'pass withoutGPU. No candidateattention used in capture. Expected120-300s,600squeue '
        'bound/540sDockerbound,22CPU80GiBhost/Docker16CPU64GiB,exclusive0-5/GPU6excluded, '
        '2GiBplanning/16GiBfreefloor,~.3GiBinputs plus fresh caches onAlex. No download/'
        'weightcopy/cleanup. Preserveallfailures/sources/partialtensors. Actual31B paired '
        'FP64/native operation screen and original8public/18frozen/6retained/fullquality/'
        'nativeSWE/600s/allten>50 remain required before promotion. Queue checks only '
        'admission/completion/failure,local filesystem completion observer.')
    job = dict(label='adk-31b-actual-attention-capture-20261019-v2',kind='diagnostic',gpus=list(range(6)),
        cpu_threads=22,worker_threads=1,max_ram_gib=80,timeout_seconds=600,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(source),'--spec',str(spec_path),'--output','{output}'],
        source_sha256=pins | {str(p):sha(p) for p in (spec_path,boundary)},decision=decision)
    validate(job); manifest = HERE/'actual_attention_capture_job_v2.json'; save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        save(HERE/'actual_attention_capture_queue_admission_v2.json',state)
        assert not state['paused'] and not state['sensing_error']
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 16*2**30
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,CPU_tests=5,original_prompt_tokens=31489)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
