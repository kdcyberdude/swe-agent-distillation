"""Bounded, device-free import/forwarding witness for native MTP plus M32."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
MODEL_CONFIG = Path(__file__).resolve().parents[1]/'inference_records/performance/e2b_qat_20261017/preparation/mtp4_M32_joint_v301/model_config.json'
WORK = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/query3_actual_import_CPU_v502_cache')
SOURCES = ('inference_adk_qat_query3_actual_cpu.py','inference_adk_qat_mtp_prefill_worker.py',
    'inference_adk_qat_mtp_worker.py','inference_adk_qat_local2d.py',
    'inference_adk_qat_prefill_worker.py','inference_adk_qat_prefill_policy.py',
    'inference_adk_qat_prefill_reuse.py','inference_adk_qat_query3_actual_worker.py',
    'inference_adk_qat_query3_policy.py','inference_adk_qat_query5_tile.py','inference_adk_qat_query3_tile.py','inference_adk_qat_query3_actual_capture.py')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(output):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    import torch
    from inference_adk_qat_query3_actual_worker import MtpQuery3ActualWorkerExtension
    import inference_adk_qat_mtp_worker as mtp
    extension = MtpQuery3ActualWorkerExtension()
    assert extension.local_attention_policy()['installed']
    assert not torch.cuda.is_initialized()
    embedding = object()
    layers = [NS(self_attn=NS(attn=NS(kv_sharing_target_layer_name=f'model.layers.{i}.self_attn.attn')))
              for i in (13,13,13,14)]
    proposer = type('Gemma4Speculator',(),{})()
    proposer.model = NS(model=NS(embed_tokens=embedding,layers=layers))
    config = NS(speculative_config=NS(method='mtp',num_speculative_tokens=2,
        rejection_sample_method='standard',draft_model_config=NS(quantization=None,dtype=torch.bfloat16)),
        model_config=NS(quantization='compressed-tensors',dtype=torch.bfloat16))
    runner = type('ModelRunner',(),{'__module__':'vllm.v1.worker.gpu.model_runner'})()
    runner.vllm_config,runner.speculator = config,proposer
    runner.model = NS(model=NS(embed_tokens=embedding))
    extension.model_runner,extension.device = runner,object()
    calls = []
    sentinel,arg,result_propose,result_verify = object(),object(),object(),object()
    def native_propose(*args,**kwargs):
        calls.append(('propose',args,kwargs));return result_propose
    def native_verify(*args,**kwargs):
        calls.append(('verify',args,kwargs));return result_verify
    prop = NS(uuid='CPU-fixture-no-device',major=0,minor=0)
    with patch.object(mtp,'_NATIVE_PROPOSE',native_propose), patch.object(mtp,'_NATIVE_VERIFY',native_verify), \
            patch.object(mtp,'_CALLS',dict(propose=0,verify=0)), \
            patch.object(torch.cuda,'get_device_properties',lambda device:prop):
        assert mtp.Gemma4Speculator.propose(sentinel,arg,flag=arg) is result_propose
        assert mtp.RejectionSampler.__call__(sentinel,arg,flag=arg) is result_verify
        assert calls == [('propose',(sentinel,arg),dict(flag=arg)),('verify',(sentinel,arg),dict(flag=arg))]
        runtime = extension.mtp_runtime()
        assert runtime['observer_installed'] and runtime['drafts']==2
        assert runtime['successful_native_calls']==dict(propose=1,verify=1)
        assert runtime['shared_embeddings'] and len(runtime['kv_sharing_targets'])==4
        assert runtime['target_dtype']==runtime['draft_dtype']=='torch.bfloat16'
        off = extension.set_prefill_attention_policy(False)
        on = extension.set_prefill_attention_policy(True)
        assert off['installed'] and not off['enabled'] and off['selected_calls']==0
        assert on['installed'] and on['enabled'] and on['selected_calls']==0
        qoff = extension.set_query5_attention_policy(False)
        qon = extension.set_query5_attention_policy(True)
        assert qoff['installed'] and qon['installed'] and not qoff['enabled'] and qon['enabled']
        assert qon['qualified_context_counts']==list(range(64,86))+[127,128]
        assert qon['selected_calls']==0 and not qon['eligible_architecture'] and not qon['effective_enabled']
        q3off = extension.set_query3_attention_policy(False)
        q3on = extension.set_query3_attention_policy(True)
        assert q3off['installed'] and q3on['installed']
        assert not q3off['enabled'] and q3on['enabled']
        assert not q3on['effective_enabled'] and not q3on['selected_calls']
        assert q3on['qualified_context_counts']==[]
        assert extension.prefill_attention_policy()['enabled']

        assert extension.mtp_runtime()['successful_native_calls']==dict(propose=1,verify=1)
    assert not torch.cuda.is_initialized()
    report = dict(passed=True,actual_installer_imports_and_source_guards_passed=True,
        combined_local_policy_installed=True,policy_toggle_preserves_MTP_hooks=True,
        native_forwarding_bodies_mocked=True,fixture_runtime=runtime,query5_fixture_policy=qon,query3_fixture_policy=q3on,
        CUDA_initialized=False,GPU_calls=0,
        scope='Real pinned installer imports and combined-class behavior only. Native proposal/verifier bodies and device-property lookup are replaced by CPU fixtures. No native MTP arithmetic, M32/five-query kernel, model, GPU runtime, output equality, accuracy or throughput qualification.')
    with (output/'report.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,CUDA_initialized=False,native_bodies_mocked=True)))


def run(output):
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,4*2**30))
    output.mkdir(parents=True,exist_ok=False)
    WORK.mkdir(exist_ok=False)
    source,results = WORK/'source',WORK/'results'
    source.mkdir();results.mkdir()
    digests = {}
    for name in SOURCES:
        original,target = Path(__file__).with_name(name),source/name
        shutil.copyfile(original,target)
        assert sha(original)==sha(target)
        digests[str(original)] = sha(original)
    assert sha(MODEL_CONFIG)=='d1b2018bd9bd9459ce40b2998c0e32ab7df693053520cfbcdcf47a93cd4410d7'
    name = f'e2b-q3-actual-import-CPU-v502-cache-{os.getpid()}'
    command = ['docker','run','--rm','--pull=never','--runtime=runc','--network=none',
        '--read-only','--cap-drop=ALL','--user=1000:1000','--cpus=1','--memory=4g',
        '--pids-limit=128','--tmpfs','/tmp:rw,size=512m',
        '--name',name,'-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void',
        '-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
        '-e','PYTHONDONTWRITEBYTECODE=1','-e','HF_HOME=/tmp/hf','-e','XDG_CACHE_HOME=/tmp/cache',
        '--mount',f'type=bind,src={source},dst=/source,readonly',
        '--mount',f'type=bind,src={MODEL_CONFIG},dst=/model/config.json,readonly',
        '--mount',f'type=bind,src={results},dst=/output',
        '--entrypoint=/usr/bin/python3',IMAGE,
        '-B','/source/inference_adk_qat_query3_actual_cpu.py','--worker','--output','/output']
    (output/'launch.json').write_text(json.dumps(dict(command=command,source_sha256=digests,
        model_config_sha256=sha(MODEL_CONFIG),work=str(WORK)),indent=2)+'\n')
    start = time.monotonic()
    timed_out = False
    stdout,stderr,code = b'',b'',None
    try:
        child = subprocess.run(command,capture_output=True,timeout=240)
        stdout,stderr,code = child.stdout,child.stderr,child.returncode
    except subprocess.TimeoutExpired as error:
        stdout,stderr,code = error.stdout or b'',error.stderr or b'',None
        timed_out = True
    finally:
        (WORK/'stdout.txt').write_bytes(stdout);(WORK/'stderr.txt').write_bytes(stderr)
        for path in (WORK/'stdout.txt',WORK/'stderr.txt'):
            shutil.copyfile(path,output/path.name)
        subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=15)
    if (results/'report.json').exists():
        shutil.copyfile(results/'report.json',output/'report.json')
    receipt = dict(passed=code==0 and not timed_out,exit_code=code,timed_out=timed_out,
        wall_seconds=time.monotonic()-start,source_sha256=digests,work=str(WORK),
        scope='Device-free bounded CPU import/forwarding fixture. No model weights, reference inputs, acting model or GPU exposed.')
    (output/'completion.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:receipt[k] for k in ('passed','exit_code','timed_out','wall_seconds')}))
    if not receipt['passed']:
        raise RuntimeError('CPU composition witness failed; preserve its stdout/stderr and source snapshot')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    worker(args.output) if args.worker else run(args.output)
