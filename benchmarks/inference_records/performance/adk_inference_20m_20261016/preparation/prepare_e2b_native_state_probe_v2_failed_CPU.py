import hashlib,json,pathlib,shutil,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';prep=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';bundle=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_native_state_probe_v2');bundle.mkdir(exist_ok=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name in ['inference_e2b_native_identity.py','inference_e2b_native_state.py']:
 source=perf/name;target=bundle/name
 if target.exists():assert sha(target)==sha(source)
 else:shutil.copyfile(source,target)
code='''import ast,hashlib,inspect,json,pathlib
from vllm.v1.worker.gpu_worker import Worker
from inference_e2b_native_state import E2BNativeStateProbe
from inference_e2b_native_identity import E2BNativeIdentity
added={name for cls in [E2BNativeStateProbe,E2BNativeIdentity] for name,value in cls.__dict__.items() if callable(value) and not name.startswith("__")}
assert added=={"e2b_native_identity","e2b_native_state"} and not added.intersection(dir(Worker))
base=pathlib.Path(inspect.getfile(Worker)).parents[2]
paths={"runner":base/"worker/gpu/model_runner.py","state":base/"worker/gpu/states.py","input":base/"worker/gpu/input_batch.py","staged":base/"worker/gpu/buffer_utils.py"}
def attributes(path,classname):
 tree=ast.parse(path.read_text());cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name==classname)
 return {node.attr for node in ast.walk(cls) if isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name) and node.value.id=="self" and isinstance(node.ctx,ast.Store)}
runner=attributes(paths["runner"],"GPUModelRunner");state=attributes(paths["state"],"RequestState");inputs=attributes(paths["input"],"InputBuffers");staged=attributes(paths["staged"],"StagedWriteTensor")
assert {"req_states","input_buffers"}<=runner and not {"input_batch","input_ids"}.intersection(runner)
assert {"all_token_ids","prompt_len","total_len","num_computed_tokens"}<=state and "input_ids" in inputs and "gpu" in staged
print(json.dumps(dict(passed=True,only_added_methods=sorted(added),native_methods_overridden=[],actual_V2_AST_schema_verified=True,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()},GPU_or_model_startups=0)))
'''
image='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399';command=['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','4g','-e','CUDA_VISIBLE_DEVICES=','-e','VLLM_TARGET_DEVICE=cpu','-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH=/probe','--mount',f'type=bind,source={bundle},target=/probe,readonly','--entrypoint','/usr/bin/python3',image,'-c',code];run=subprocess.run(command,text=True,capture_output=True,timeout=60)
raw=prep/'e2b_native_state_V2_image_schema_CPU_v1.txt';raw.write_text(run.stdout+run.stderr);assert run.returncode==0,run.stdout+run.stderr;result=json.loads(next(line for line in reversed(run.stdout.splitlines()) if line.startswith('{')));assert result['passed']
proof=dict(passed=True,model_startups=0,GPU_admitted=False,CPU_regression_cases=10,image_id=image,bundle=str(bundle),files_sha256={p.name:sha(p) for p in bundle.iterdir()},test_source_sha256=sha(perf/'test_inference_e2b_native_state.py'),CPU_image_class_conflict_check=result,source_sha256={str(p):sha(p) for p in [pathlib.Path(__file__),raw,prep/'e2b_native_state_V2_buffer_schema_red_CPU_v1.json']},scope='Correctedobserver CPUonly. Three actualV2 protocol regressions fail priorV1-onlysource, all10passcorrectedcode. ExactimageWorker classmethodconflicts and actualV2 constructor ASTschemas verified, no CUDAcapability/modelstartup claimed. Observer supports unchanged nativeV1orV2 choice, appliesno stagedwrites and exportsno unmatchedbuffers. Native9/API6 exactcontrolreproduction stillrequired beforestateinterpretation.')
(prep/'e2b_native_state_probe_CPU_v2_UNADMITTED.json').write_text(json.dumps(proof,indent=2)+'\n');shutil.copyfile(pathlib.Path(__file__),prep/pathlib.Path(__file__).name);print(json.dumps(proof,indent=2))
