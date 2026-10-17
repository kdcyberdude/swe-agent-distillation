import hashlib,importlib.util,json,pathlib,shutil,subprocess,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';sys.path.insert(0,str(perf));import inference_adk_e2b_batch_control as controller
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();spec=json.loads((perf/'research/inference_adk_e2b_batch_control_20261016_v1.json').read_text());prepared=art/'e2b32k_batch_control_v3';prepared.mkdir(exist_ok=True)
for name,digest in spec['prepared_sources_sha256'].items():
 source=pathlib.Path(spec['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
spec['prepared']=str(prepared);spec['overrides']['port']=20315;spec['overrides']['vllm_extra_args'] += ['--seed','42']
spec['contract']='V3 nativeAPI engine seed alignment ONLY relative to closedcompiledv1: add--seed42, preserveallotheroriginalv1flags/requests/shape/.8memory/physicalGPU0. ActualoldAPIlogs showengine seed0 despiteperrequestseed42; originalofflineengine42. NewsameimageofflineMP0B6control matchesall12originalresponses, including408correct260stop, so API/policyboundary meritsisolation. Greedyseedshouldnotnormallychangechoices, so thisis a diagnostic, not a claimedrootcause. Six exact originalcompanionprompts396/402/408/414/420/426, serial/batch/serial/batchrepeat,512naturalgreedy42/top5/noAPC/originalBF16/KVauto/32K/maxseq6/chunk2048/fastprefillOFF. Reusefull1501stock reference/output/grade/hashes, preservefailed0.9API/0.8compiled/eagercontrols andsuccessfulofflinecontrol. No corpus/cap/precision/qualitythresholdchange andno answers/tests inHTTP. NoMirage/final600s/fullquality/speedclaim. ActualCLIparser/Dockerargs/originalinputs CPUgate beforeadmission. All0–5reserved/exclude6; bounded600squeue22CPU195GiB/16CPU64GiBDocker. Freshseed0/42engines differinrestart aswell, so positive resultalonecannotprovesolecause.'
path=perf/'research/inference_adk_e2b_batch_control_20261016_v3.json';path.write_text(json.dumps(spec,indent=2)+'\n');controller.contract(spec);sys.path.insert(0,str(prepared));base=json.loads((prepared/'run-config.json').read_text());checks=[]
def boundary(args,settings,configure):
 module=importlib.util.spec_from_file_location('e2b_seed_cpu',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(module);module.loader.exec_module(benchmark);configure(benchmark);c=benchmark.normalize(base|settings['overrides'],prepared);command=benchmark.docker_command(c,prepared,pathlib.Path('/CPU_NO_ENGINE'),'CPU_NO_ENGINE');flags=c['vllm_extra_args']
 assert flags[flags.index('--seed')+1]=='42' and flags.count('--seed')==1 and '--enforce-eager' not in flags and '--no-enable-prefix-caching' in flags and '--worker-cls' not in flags
 assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['gpu_memory_utilization'],c['data_parallel'])==(10,32768,24576,.8,6)
 assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and c['native_vllm_python']=='/usr/bin/python3'
 checks.append(dict(actual_controller_normalizer_Docker_flow=True,port=c['port'],engine_seed_flag='42'))
controller.native.run=boundary;controller.run(SimpleNamespace(spec=path,output=pathlib.Path(tempfile.mkdtemp(prefix='e2b-seed-cpu-'))/'controller'),spec);assert len(checks)==1
program='''import json,torch
import vllm.platforms as platforms
from vllm.platforms.cpu import CpuPlatform
platforms.current_platform=CpuPlatform()
from vllm.entrypoints.launchers.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
parser=make_arg_parser(FlexibleArgumentParser())
a=parser.parse_args(['--model','/model']);b=parser.parse_args(['--model','/model','--seed','42'])
assert a.seed==0 and b.seed==42 and not torch.cuda.is_initialized()
print(json.dumps(dict(actual_native_CLI_parser=True,CPU_platform_for_parser_defaults=True,default_engine_seed=a.seed,explicit_engine_seed=b.seed,CUDA_initialized=False)))
'''
r=subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','4g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1',spec['image_id'],'-'],input=program,capture_output=True,text=True,check=True)
parserproof=json.loads(next(l for l in reversed(r.stdout.splitlines()) if l.startswith('{')));out=dict(passed=True,model_startups=0,spec_sha256=sha(path),controller_sha256=sha(pathlib.Path(spec['campaign_driver'])),checks=checks,actual_image_CLI_parser=parserproof,original_full_reference_verified=True,scope='CPUonly preparation; unchanged v1driver and original sixpayloads/schema/reference. Explicitengine seed42only servingflagchange; no GPUmodeloutcomes or rootcause claim.')
(d/'e2b_engine_seed_controller_CPU_v3.json').write_text(json.dumps(out,indent=2)+'\n');shutil.copyfile(pathlib.Path(__file__),d/pathlib.Path(__file__).name);print(json.dumps(out))
