"""Replay the real Docker/entry/constructor paths with all execution stubbed."""
import hashlib
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
import inference_adk_qat_attention_probe as runner
import inference_adk_qat_mtp_prefill_witness as original
import inference_adk_qat_mtp_query5_witness as candidate
from gpu_queue import UUIDS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    target = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/MTP4_M32_query5_argv_CPU_v351/fixture')
    target.mkdir(parents=True,exist_ok=False)
    entry = Path(candidate.__file__)
    commands = []
    for gpu,arch in ((0,'sm120'),(2,'sm89')):
        spec = json.loads((HERE.parent/f'mtp4_native_v279/{arch}_spec.json').read_text())
        spec.update(work=str(target/f'gpu{gpu}/work'),container=f'CPU-only-MTP-M32-argv-{arch}',
            source_sha256={str(p):sha(p) for p in (entry,Path(runner.__file__))})
        def no_execution(command,**kwargs):
            if command[:2]==['docker','run']:
                assert command[command.index('--gpus')+1]=='device='+UUIDS[gpu]
                assert command[command.index('--cpus')+1]=='4'
                assert command[command.index('--memory')+1]=='22g'
                assert '/code/'+entry.name in command
                for source,destination in ((spec['model'],'/model'),(spec['capture'],'/capture'),
                        (spec['reference'],'/reference'),(str(ROOT/'benchmarks/training_perf'),'/code')):
                    assert f'type=bind,src={source},dst={destination},readonly' in command
                results = Path(spec['work'])/'results'
                results.mkdir()
                (results/'results.json').write_text(json.dumps(dict(passed=True,GPU_UUID=UUIDS[gpu],fixture_only=True)))
                commands.append(command)
            else:
                assert command==['docker','rm','-f',spec['container']]
            return types.SimpleNamespace(returncode=0)
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':UUIDS[gpu]}),patch.object(runner.subprocess,'run',no_execution):
            runner.run(spec,target/f'gpu{gpu}/queue',projection=True,worker_script=entry.name)
    forwarded = []
    def record_worker(*args):
        forwarded.append([str(p) for p in args])
    argv = [str(entry),'--worker','--capture','/capture','--reference','/reference','--output','/work/results']
    # The candidate's __main__ parser is checked statically; constructors below execute real worker paths.
    import ast
    tree = ast.parse(entry.read_text())
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'worker'
        and ast.unparse(node) == 'worker(args.capture, args.reference, args.output)' for node in ast.walk(tree))
    reference,capture = target/'constructor_reference',target/'constructor_capture'
    reference.mkdir();capture.mkdir()
    settings = dict(requests_file='synthetic_requests.jsonl',requests_sha256='0'*64,
        assistant_revision='CPU-fixture-only',assistant_files=[dict(name=f'file{i}',sha256=str(i)*64) for i in range(1,7)])
    (reference/'witness.json').write_text(json.dumps(settings))
    expected = {Path('/model/config.json'):candidate.CONFIG_SHA,
        Path('/model/model.safetensors'):candidate.CHECKPOINT_SHA,
        capture/settings['requests_file']:settings['requests_sha256']}
    expected.update({reference/'assistant'/r['name']:r['sha256'] for r in settings['assistant_files']})
    def fake_sha(path):
        return candidate.INPUT_PROCESSOR_SHA if path.name=='input_processor.py' else expected[path]
    class ConstructorBound(Exception):
        pass
    constructors = []
    def bind_constructor(**kwargs):
        constructors.append(kwargs)
        raise ConstructorBound
    fake_vllm = types.ModuleType('vllm')
    fake_vllm.__file__ = str(target/'no_native_execution/__init__.py')
    fake_vllm.LLM,fake_vllm.SamplingParams = bind_constructor,object
    fake_torch = types.ModuleType('torch')
    fake_torch.cuda = types.SimpleNamespace(get_device_properties=lambda i:object())
    def validate_fake_device(properties,visible):
        assert visible==UUIDS[0]
    with patch.dict(sys.modules,{'vllm':fake_vllm,'torch':fake_torch}), \
            patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':UUIDS[0]}), \
            patch.object(original,'sha',fake_sha),patch.object(candidate,'sha',fake_sha), \
            patch.object(original,'read_request',lambda p:dict(prompt_token_ids=[11,12,13])), \
            patch.object(candidate,'read_request',lambda p:dict(prompt_token_ids=[11,12,13])), \
            patch.object(original,'validate_device_identity',validate_fake_device), \
            patch.object(candidate,'validate_device_identity',validate_fake_device):
        try:
            original.worker(capture,reference,target/'original_constructor')
        except ConstructorBound:
            pass
        else:
            raise AssertionError('The original constructor was not intercepted')
        try:
            candidate.worker(capture,reference,target/'candidate_constructor')
        except ConstructorBound:
            pass
        else:
            raise AssertionError('The candidate constructor was not intercepted')
    assert len(constructors)==2
    restored = dict(constructors[1])
    restored['worker_extension_cls'] = constructors[0]['worker_extension_cls']
    assert constructors[1]['max_num_seqs']==128 and constructors[0]['max_num_seqs']==12
    restored['max_num_seqs'] = constructors[0]['max_num_seqs']
    assert restored==constructors[0]
    assert constructors[1]['worker_extension_cls']=='inference_adk_qat_mtp_query5_worker.MtpQuery5WorkerExtension'
    paths = (Path(__file__),entry,Path(runner.__file__),Path(original.__file__))
    report = dict(passed=True,actual_Docker_argv_replays=commands,entrypoint_forwarding=forwarded,
        original_constructor_kwargs=constructors[0],candidate_constructor_kwargs=constructors[1],
        constructor_identity_except_worker_extension_and_max_num_seqs=True,input_hashes_and_device_mocked=True,
        source_sha256={str(p):sha(p) for p in paths},
        scope='CPU-only actual maintained Docker argv, entrypoint and both real worker constructor paths. Subprocess, input-hash/device checks and LLM construction are intercepted; all constructor kwargs match except the declared composed extension and12->128 sequence ceiling. Synthetic fixture data stays on Alex. No Docker process, acting model, native config/model construction, CUDA, numerics or performance qualification.')
    with (HERE/'argv_binding_CPU_v351.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,Docker_argv_replays=2,constructor_identity_except_worker_and_max_num_seqs=True,execution_calls=0)))
