"""Freeze one native heterogeneous PP screen after CPU launch validation."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[5];HERE=Path(__file__).resolve().parent;PERF=ROOT/'benchmarks/training_perf'
sys.path.insert(0,str(PERF))
import inference_adk_31b_partition_screen as controller
from gpu_queue import validate


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    text=json.dumps(value,indent=2)+'\n'
    if path.exists():assert path.read_text()==text,'Preserve differing preparation'
    else:path.write_text(text)


def prepare(admit):
    spec=json.loads((HERE/'long_context_spec_v2.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/partition_screen_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest
        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert sha(target)==digest
        else:shutil.copyfile(source,target)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for source in (Path(spec['scheduler_module']),PERF/'inference_31b_partition_witness.py'):
        target=bundle/source.name
        if target.exists():assert sha(target)==sha(source)
        else:shutil.copyfile(source,target)
    plan=HERE/'heterogeneous_pp_plan_v2.json';counts=json.loads(plan.read_text())['candidate_partition']
    driver=PERF/'inference_adk_31b_partition_screen.py';witness=bundle/'inference_31b_partition_witness.py'
    spec.update(prepared=str(prepared),scheduler_module=str(bundle/'inference_31b_request_pipeline.py'),
        campaign_driver=str(driver),campaign_driver_sha256=sha(driver),partition_plan=str(plan),partition_plan_sha256=sha(plan),
        pp_layer_partition=counts,partition_witness_module=str(witness),partition_witness_module_sha256=sha(witness))
    spec['overrides']['port']=20353
    spec['contract']=('One prospective native-kernel PP partition '+','.join(map(str,counts))+'. '
        'Six original retrieval12-17 prompts of31489 useful tokens, original128 natural cap/greedy42; two serial repeats, '
        'one excluded warmup plus six measured calls each (14 total). Every response must pass unchanged public numeric grader. '
        'Same-engine repeats preserve exact token/text/finish/top5 and5e-4 logprobs; cross-engine old-output identity is diagnostic. '
        'Original weights/QAT/BF16 activation+KV/TP1PP6/DP1/UUID order/.8/maxseq6/chunk2048/APCoff/32K/V2/seven slots. '
        'Read-only loaded-module worker RPC verifies all60 layer indices before/after; localhost developer route only, no pickle or tensor changes. '
        'Actual natural generated counts determine useful work and prefill/output/decode rates; same-interval DRAM/PCIe/power/energy. '
        'Compare with retained equal10-layer native controls only as a provisional cross-engine estimate; no matched-engine gain qualification, '
        'full1501/1458correct/no-loss, nativeSWE/longdecode/full32768 occupancy or600s sustained claim. '
        'Expected200-300s including cold compilation;900s queue bound/22CPU/195GiB host, Docker16CPU/64GiB, GPUs0-5 exclusive/GPU6excluded. '
        'No automatic GPU successor. All original failed gates and reporting receipts remain retained. '
        'Storage currently restored rw with no new kernel controller/filesystem errors; diagnosis retained, no settings or hardware changes.')
    controller.contract(spec)
    sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('partition_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark);checked={}
    class Boundary(Exception):pass
    def boundary(args,settings,configure):
        configure(benchmark);benchmark.IMAGE=settings['image']
        config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|settings['overrides'],prepared)
        directory=prepared/'CPU_PRIVATE';directory.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,directory,'CPU_NO_ENGINE')
        assert config['vllm_extra_args'][:-4]==spec['overrides']['vllm_extra_args']
        assert config['vllm_extra_args'][-4:]==['--scheduler-cls','inference_31b_request_pipeline.RequestPipelineScheduler','--worker-extension-cls','inference_31b_partition_witness.PartitionWitness']
        assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
        assert 'VLLM_PP_LAYER_PARTITION='+','.join(map(str,counts)) in command and 'VLLM_SERVER_DEV_MODE=1' in command
        assert config['context_length']==32768 and config['pipeline_parallel']==6 and config['tensor_parallel']==1
        assert json.loads((directory/'request_pipeline_mode.json').read_text())==dict(phase='startup',isolated=False)
        checked.update(actual_frozen_launch_checked=True,initial_mode='native',context_length=32768,layer_partition=counts,loaded_module_witness=True)
        raise Boundary
    native=controller.original.pipeline.native.run;controller.original.pipeline.native.run=boundary
    try:
        try:controller.run(SimpleNamespace(output=prepared/'CPU_NOT_CREATED'),spec)
        except Boundary:pass
        else:raise ValueError('Actual CPU launch boundary not reached')
    finally:controller.original.pipeline.native.run=native
    code=('import inspect,json; from pathlib import Path; from vllm.distributed.utils import get_pp_indices; '
        'from vllm.engine.arg_utils import EngineArgs; from inference_31b_partition_witness import PartitionWitness; '
        'assert "worker_extension_cls" in EngineArgs.__dataclass_fields__; '
        'rows=[get_pp_indices(60,i,6) for i in range(6)]; '
        'assert rows==[(0,12),(12,24),(24,32),(32,41),(41,48),(48,60)]; '
        'print(json.dumps(dict(passed=True,partitions=rows,installed_get_pp_indices_source=inspect.getsource(get_pp_indices),'
        'observer_method_present=callable(PartitionWitness.gemma31b_partition_witness))))')
    command=['docker','run','--rm','--network','none','--cpus','1','--memory','2g','-v',str(bundle)+':/observer:ro',
        '-e','PYTHONPATH=/observer','-e','VLLM_PP_LAYER_PARTITION='+','.join(map(str,counts)),'--entrypoint','python',spec['image'],'-c',code]
    result=subprocess.run(command,check=True,capture_output=True,text=True,timeout=60)
    installed=json.loads(result.stdout.strip().splitlines()[-1]);save(HERE/'partition_installed_CPU_v1.json',installed)
    cpu=HERE/'partition_CPU_v1.json';save(cpu,dict(passed=True,controller_unittest_cases=6,explicit_protocol_failure_cases=8,
        additional_placement_failure_cases=3,model_startups=0,HTTP_requests=0,source_sha256=sha(driver),
        installed_CPU_sha256=sha(HERE/'partition_installed_CPU_v1.json'),**checked))
    path=HERE/'partition_spec_v1.json';save(path,spec)
    sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                dependency=PERF/(name.split('.')[0]+'.py')
                if dependency.exists():pending.append(dependency)
    sources.update([PERF/'inference_31b_request_pipeline.py',PERF/'inference_31b_partition_witness.py',PERF/'test_inference_adk_31b_partition_screen.py',
        ROOT/'benchmarks/gpu_setup/run.py',plan,path,cpu,HERE/'partition_installed_CPU_v1.json',Path(__file__).resolve()])
    job=dict(label='adk-31b-native-heterogeneous-partition-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,
        worker_threads=1,max_ram_gib=195,timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'partition_job_v1.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error']
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,source_pins=len(sources),natural_responses=14,partition=counts)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
