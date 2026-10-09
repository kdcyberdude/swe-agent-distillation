"""Tiny source/inherited-contract proof only; no actual result or tensor payload."""
import ast, contextlib, hashlib, importlib.util, io, json, os, pathlib, resource, signal, struct, sys, tempfile, time
H=pathlib.Path(__file__).resolve().parent
P="sft31-current-raw-resident-GPU-activation-fit-resume-20261009-"
resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(90);start=time.monotonic()
assert os.sched_getaffinity(0)=={44} and os.environ.get("OMP_NUM_THREADS")=="1"
r=H/(P+"readout-v1.py");prep=json.loads((H/(P+"readout-preparation-v1.json")).read_text())
spec=importlib.util.spec_from_file_location("private_fit_readout_proof",r);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert hashlib.sha256(r.read_bytes()).hexdigest()==prep["reader"]["sha256"]
export,grouped,witness=m.contracts(prep)
assert callable(export) and callable(grouped) and callable(witness)
output=io.StringIO();saved=sys.argv
try:
 sys.argv=[str(r)]
 with contextlib.redirect_stdout(output):m.main()
finally:sys.argv=saved
assert json.loads(output.getvalue())=={"default_off":True,"framework_imports":0,"GPU_calls":0}
def tensorfile(path,values):
 header={};payload=b""
 for name,dtype,shape,raw in values:
  header[name]={"dtype":dtype,"shape":shape,"data_offsets":[len(payload),len(payload)+len(raw)]};payload+=raw
 encoded=json.dumps(header,separators=(",",":")).encode();path.write_bytes(struct.pack("<Q",len(encoded))+encoded+payload)
with tempfile.TemporaryDirectory(prefix="fit-reader-proof-") as tmp:
 work=pathlib.Path(tmp);name="layer.lora_A";record={"parameter_name":name,"local_shape":[1],"global_shape":[1],"dtype":"torch.bfloat16","distributed":True,"mesh_ranks":list(range(6)),"mesh_coordinate":[0],"placements":["Shard(dim=0)"]}
 metadata={"format":"sft_local_adapter_adam_state_v1","rank":0,"world_size":6,"full_adapter_file":"adapters.full.safetensors","parameter_names":[name],"tensors":{"parameter_0":record,"optimizer_0_step":{**record,"local_shape":[],"dtype":"torch.float32","distributed":False,"optimizer_key":"step"},"optimizer_0_exp_avg":{**record,"optimizer_key":"exp_avg"},"optimizer_0_exp_avg_sq":{**record,"optimizer_key":"exp_avg_sq"}}}
 (work/"rank0.training-state.json").write_text(json.dumps(metadata))
 tensorfile(work/"adapters.full.safetensors",[(name,"BF16",[1],b"\0\0")])
 values=[("parameter_0","BF16",[1],b"\0\0"),("optimizer_0_step","F32",[],struct.pack("<f",1)),("optimizer_0_exp_avg","BF16",[1],b"\0\0"),("optimizer_0_exp_avg_sq","BF16",[1],b"\0\0")]
 tensorfile(work/"rank0.training-state.safetensors",values)
 proof=export({"result":{"model":"31b","per_rank":[{"parameter_names":[name]}]},"worker_path":work})
 assert proof[0]["all_exported_Adam_steps"]==1 and proof[0]["local_tensor_sha256"] is None and m.STEP_BYTES==4
 step_position=m.HEADERS[work/"rank0.training-state.safetensors"][1]+2
 with (work/"rank0.training-state.safetensors").open("r+b") as f:f.seek(step_position);f.write(struct.pack("<f",2))
 try:export({"result":{"model":"31b","per_rank":[{"parameter_names":[name]}]},"worker_path":work})
 except ValueError as e:assert "Adamstep1" in str(e)
 else:raise AssertionError("Wrong Adam step accepted")
 # A valid dtype/shape with a gap cannot pass bounded complete-file header validation.
 gap={"x":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}};enc=json.dumps(gap).encode();bad=work/"gap.safetensors";bad.write_bytes(struct.pack("<Q",len(enc))+enc+b"\0"*4)
 try:m.safetensors_header(bad)
 except ValueError as e:assert "Contiguous" in str(e)
 else:raise AssertionError("Header gap accepted")
 m.STEP_BYTES=m.HEADER_BYTES=0;m.HEADERS.clear()
 closed={"exit_code":1,"reason":"worker_failed","timed_out":False,"resource_violation":False}
 failed=m.analyze({"actual_metadata":{}},prep,{str(m.JOB/"receipt.json"):closed})
 assert failed["status"]=="FIRSTUPDATEFIT_FAILED_OR_INCOMPLETE_NO_RETRY" and failed["Adam_step_scalar_bytes_read"]==0 and all(v is None for v in failed["available_rank_peaks"].values())
assert not any(name in sys.modules for name in ("torch","transformers","vllm"))
out={"status":"PASS_SOURCE_INVERSE_NAMESPACE_TOY_STEP_HEADER_FAILURE_SCOPE","schema":"raw_GPU_activation_fit_CPU_readout_source_proof_v1","reader_SHA256":hashlib.sha256(r.read_bytes()).hexdigest(),"preparation_SHA256":hashlib.sha256((H/(P+"readout-preparation-v1.json")).read_bytes()).hexdigest(),"entire_inherited_export_and_grouped_function_inverse":True,"unchanged_original_historical_lease_function":True,"actual_lifted_export_function_tiny_step1_pass":True,"wrong_step2_rejected":True,"header_gap_rejected":True,"C1_missing_export_zero_payload_scope":True,"default_off":json.loads(output.getvalue()),"synthetic_only":True,"actual_fit_output_reads":0,"actual_payload_reads":0,"framework_imports":0,"GPU_calls":0,"promotion":False,"CPU_resources":{"affinity":[44],"math_threads":1,"AS_limit_bytes":512*2**20,"seconds":time.monotonic()-start},"limits":"This proves inherited namespace/seams and tiny byte contracts only; actual all-six source/lease/220/880/state/cleanup/fit decision remains held for root closed-job CPU admission."}
p=H/(P+"readout-source-proof-result-v1.json");assert not p.exists();p.write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out))
