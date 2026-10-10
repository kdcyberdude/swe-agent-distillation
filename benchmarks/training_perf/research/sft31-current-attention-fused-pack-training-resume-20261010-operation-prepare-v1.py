"""Append-only source preparation and targeted operation-binding CPU proof."""
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from types import SimpleNamespace

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
P = "sft31-current-attention-fused-pack-training-resume-20261010-"
OLD = "sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-"
EF = "sft31-current-attention-deterministic-empty-fill-resume-20261010-"
START = time.monotonic()
checks, pins = {}, {}


def check(name, ok):
    if not ok: raise AssertionError(name)
    checks[name] = True


def pin(path):
    raw = Path(path).read_bytes()
    item = dict(path=str(Path(path).resolve()), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    pins[item["path"]] = item
    check("compact_unique_source_metadata_under32MiB", sum(x["bytes"] for x in pins.values()) < 32*2**20)
    return item


def load(path, name):
    pin(path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path, source):
    check("new_owned_source_only_"+path.name, not path.exists() and path.parent == H and path.name.startswith(P))
    path.write_text(source)
    return pin(path)


def make_seams(old, scope, core_pin, ef_seams):
    prefix = P+"operation-"+scope+"-"
    backend_start = old.index("def private_backend(native, precision):")
    backend_end = old.index("def validate_manual_meta", backend_start)
    backend = old[backend_start:backend_end]
    changed = backend.replace("owned.bind_kernel()", "owned._bind_kernel()")
    changed = changed.replace("owned.bind_kernel = lambda: guard", "owned._bind_kernel = lambda: guard")
    changed = changed.replace('core = owned.create(_runtime_torch, scope="'+scope+'", enabled=True)', 'core = owned.create(_runtime_torch, enabled=True)')
    window = "1024" if scope == "local" else "None"
    changed = changed.replace("forward=core.forward, vjp=core.vjp", "forward=lambda q,k,v: core.forward(q,k,v,"+window+"),\n        vjp=lambda q,k,v,go: core.vjp(q,k,v,go,"+window+")")
    changed = changed.replace("_pack_ledger=core.pack_ledger", "_pack_ledger=core.packing_ledger, _fill_ledger=core.fill_ledger")
    restore_seam = next(x for x in ef_seams if x[0] == "def private_backend(native, precision):")
    restore_function = restore_seam[1].split("def private_backend(native, precision):")[0]
    run_extension = next(x for x in ef_seams if x[0] == "rendered_run = transform(original_run, RUN_SEAMS)")
    run_extension = (run_extension[0], run_extension[1].replace("        report.setdefault('full_operations_completed', 0)\\n", ""))
    # The inherited fused run already sets this field in its finally block.
    scope_finished = next(x for x in ef_seams if x[0] == "        self.finished = False")
    scope_report = next(x for x in ef_seams if x[0] == "        report = dict(complete_forward_calls=")
    return [
        ('PREFIX = "'+OLD+'operation-'+scope+'-"', 'PREFIX = "'+prefix+'"'),
        ('CANDIDATE = HERE / "'+OLD+'candidate-v2.py"', 'CANDIDATE = HERE / "'+P+'candidate-v1.py"'),
        ('require(sha(CANDIDATE) == "92994a25aa8ac27d265cce679c9f0e3ae92cf708c23c0e0503b84b72140bd4be"', 'require(sha(CANDIDATE) == "'+core_pin['sha256']+'"'),
        ('admitted-runner-gpu{card}-v2.json', 'admitted-runner-gpu{card}-v1.json'),
        ('prepare-runner-gpu{card}-v2.json', 'prepare-runner-gpu{card}-v1.json'),
        (backend, restore_function+changed),
        scope_finished, scope_report,
        ('actual_fused_pack_ledger=dict(self.backend._fused_ledger),actual_Triton_JIT_ledger=jit_report)',
         'actual_fused_pack_ledger=dict(self.backend._fused_ledger),actual_Triton_JIT_ledger=jit_report,\n            actual_empty_fill_ledger=dict(self.backend._fill_ledger),empty_fill_initial=self.fill_initial,\n            empty_fill_final=bool(self.torch.utils.deterministic.fill_uninitialized_memory))'),
        ('and PRELUDE_RECEIPT.get("passed") and PRELUDE_RECEIPT.get("flags_restored"),',
         'and PRELUDE_RECEIPT.get("passed") and PRELUDE_RECEIPT.get("flags_restored")\n                and self.backend._fill_ledger == dict(entries=4,completed=4,restored=4,incoming=[self.fill_initial]*4,secondary_errors=[])\n                and report["empty_fill_final"] == self.fill_initial,'),
        ('"PRELUDE_RECEIPT": PRELUDE_RECEIPT,', '"PRELUDE_RECEIPT": PRELUDE_RECEIPT, "restore_fill": restore_fill,'),
        ("                    entry['actual_Triton_JIT_ledger'] = entry['strict_scope']['actual_Triton_JIT_ledger']\", 1),",
         "                    entry['actual_Triton_JIT_ledger'] = entry['strict_scope']['actual_Triton_JIT_ledger']\\n\"\n     \"                    entry['actual_empty_fill_ledger'] = dict(backend._fill_ledger)\", 1),"),
        ('ACTUAL_'+scope.upper()+'_CENTERED_BF16_FUSED_DS_PACK_MANUAL_OPERATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD',
         'ACTUAL_'+scope.upper()+'_GENERIC_CENTERED_BF16_FUSED_PACK_EMPTY_FILL_OPERATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD'),
        ("implementation='manual_centered_BF16_fused_dS_pack_mm'", "implementation='generic_centered_BF16_fused_pack_empty_fill'"),
        ("output / 'centered-BF16-fused-dS-pack-manual-screen.json'", "output / 'centered-BF16-fused-pack-training-screen.json'"),
        run_extension,
    ]


def run():
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,4*2**30))
    check("CPU44_emptyCVD_math1", os.sched_getaffinity(0) == {44} and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and all(os.environ[x] == "1" for x in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")))
    core_pin = pin(H/(P+"candidate-v1.py"))
    core_proof = pin(H/(P+"proof-v1.json"))
    check("reuse48_generic72cases_no_replay", json.loads(Path(core_proof["path"]).read_text())["checks_count"] == 48)
    ef_path = H/(EF+"operation-local-worker-v1.py")
    pin(ef_path)
    ef_seams = ast.literal_eval(next(n.value for n in ast.parse(ef_path.read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id == "_SOURCE_SEAMS" for t in n.targets)))
    descriptor_path = H/"sft31-current-attention-centered-BF16-resume-20261010-proof-v1.py"
    check("descriptor_source_pin", pin(descriptor_path)["sha256"] == "646ed871962a2b1947fc21edd8220714572207133f5e49a394fbe58dee10200a")
    definitions = [n for n in ast.parse(descriptor_path.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ("broadcast","Descriptor","Torch")]
    device = SimpleNamespace(type="cuda"); calls = dict(mm=0,copy=0,outer_add=0,analytic_zero=0)
    dn = dict(check=check,calls=calls,device=device,SimpleNamespace=SimpleNamespace,math=math)
    exec(compile(ast.Module(body=definitions,type_ignores=[]),str(descriptor_path)+":definitions_only","exec"),dn)
    Descriptor,Torch=dn["Descriptor"],dn["Torch"]
    Descriptor.numel=lambda self:math.prod(self.shape)
    def stride(self):
        out,step=[],1
        for n in reversed(self.shape):out.append(step);step*=n
        return tuple(reversed(out))
    Descriptor.stride=stride
    det=dict(enabled=False,warn=False)
    Torch.are_deterministic_algorithms_enabled=staticmethod(lambda:det["enabled"])
    Torch.is_deterministic_algorithms_warn_only_enabled=staticmethod(lambda:det["warn"])
    Torch.use_deterministic_algorithms=staticmethod(lambda enabled,warn_only=False:det.update(enabled=enabled,warn=warn_only))
    Torch.utils=SimpleNamespace(deterministic=SimpleNamespace(fill_uninitialized_memory=True))
    class Kernel:
        def __getitem__(self,grid):
            def launch(*args,**options):
                return SimpleNamespace(hash=hashlib.sha256(repr(args[5:]).encode()).hexdigest(),metadata=SimpleNamespace(enable_fp_fusion=False,enable_reflect_ftz=False,num_warps=4,target=SimpleNamespace(backend="cuda",arch=capability[0]*10+capability[1])),asm={"ptx":"sub.rn.f32 a,b,c; mul.rn.f32 a,b,c; sub.rn.f32 a,b,c; cvt.rn.bf16.f32 a,b;"})
            return launch
    results, workers, preparations = [], {}, {}
    for scope in ("local","global"):
        old_path=H/(OLD+"operation-"+scope+"-worker-v2.py")
        old_pin=pin(old_path);ancestor=load(old_path,"frozen_fused_"+scope)
        seams=make_seams(ancestor._rendered,scope,core_pin,ef_seams)
        rendered=ancestor._rendered
        for before,after in seams:
            check(scope+"_unique_new_seam_"+str(len(rendered)), rendered.count(before)==1)
            rendered=rendered.replace(before,after,1)
        inverse=rendered
        for before,after in reversed(seams):
            check(scope+"_unique_inverse_"+str(len(inverse)),inverse.count(after)==1)
            inverse=inverse.replace(after,before,1)
        check(scope+"_whole_rendered_worker_inverse",inverse==ancestor._rendered)
        wrapper = '"""Default-off generic fused-pack operation binding; exact frozen inverse."""\nfrom pathlib import Path as _SourcePath\nimport hashlib as _source_hashlib\nimport importlib.util as _source_importlib\n_SOURCE = _SourcePath(__file__).resolve().parent / '+repr(old_path.name)+'\n_SOURCE_SHA = '+repr(old_pin['sha256'])+'\n_SOURCE_SEAMS = '+repr(seams)+'\nif _source_hashlib.sha256(_SOURCE.read_bytes()).hexdigest() != _SOURCE_SHA:\n    raise ValueError("Frozen fused V2 runner source pin")\n_spec = _source_importlib.spec_from_file_location("private_frozen_fused_v2_'+scope+'", _SOURCE)\n_ancestor = _source_importlib.module_from_spec(_spec); _spec.loader.exec_module(_ancestor)\n_payload = _ancestor._rendered\n_rendered = _payload\nfor _before, _after in _SOURCE_SEAMS:\n    if _rendered.count(_before) != 1: raise ValueError("One exact generic operation seam")\n    _rendered = _rendered.replace(_before, _after, 1)\n_inverse = _rendered\nfor _before, _after in reversed(_SOURCE_SEAMS):\n    if _inverse.count(_after) != 1: raise ValueError("One exact generic operation inverse")\n    _inverse = _inverse.replace(_after, _before, 1)\nif _inverse != _payload: raise ValueError("Whole fused V2 operation inverse")\nexec(compile(_rendered, str(__file__)+":generic_fused_pack_operation", "exec"), globals())\n'
        new_path=H/(P+"operation-"+scope+"-worker-v1.py")
        workers[scope]=write(new_path,wrapper)
        worker=load(new_path,"generic_fused_pack_"+scope)
        check(scope+"_actual_worker_inverse_and_shared_callback_globals",worker._inverse==worker._payload and worker.private_backend.__globals__ is worker.__dict__ and worker.ManualScope.region.__wrapped__.__globals__ is worker.__dict__ and worker.namespace["private_backend"] is worker.bound_backend and worker.namespace["restore_fill"] is worker.restore_fill)
        check(scope+"_actual_compiled_controller_new_namespaces",worker.transform(worker.original_run,worker.RUN_SEAMS)==worker.rendered_run and "admitted-runner-gpu{card}-v1.json" in worker._rendered and P+"operation-"+scope+"-" in worker._rendered)
        for card in (0,3):
            capability=(12,0) if card==0 else (8,9)
            Torch.cuda=SimpleNamespace(get_device_capability=lambda:capability)
            for incoming_fill in (True,False):
                fake_os=SimpleNamespace(environ={"CUBLAS_WORKSPACE_CONFIG":":4096:8","TRITON_CACHE_DIR":"/CPU-source-proof-only/"+scope+str(card)})
                worker.os=fake_os;worker._runtime_torch=Torch;worker.namespace["_runtime_torch"]=Torch
                real_load=worker.load
                def loaded(path,name):
                    module=real_load(path,name)
                    if Path(path)==worker.CANDIDATE:module._bind_kernel=lambda:Kernel()
                    if Path(path)==worker.RUNTIME:
                        module.os=fake_os;module.cache_bytes=lambda p:dict(files=0,bytes=0,CPU_standin=True)
                        def prelude(torch,guard,flags,restore_flags,receipt):
                            torch.use_deterministic_algorithms(True)
                            guard[(1,)](None,None,None,None,None,182,7,13,256,32,2,300,39,3,24,3,True,BLOCK=256,num_warps=4,enable_fp_fusion=False,enable_reflect_ftz=False)
                            restore_flags(torch,[False]*5);guard.stage="operation"
                            receipt.update(passed=True,flags_restored=True,unchanged182_body_reused=True)
                        module.prelude=prelude
                    return module
                worker.load=loaded
                try:
                    Torch.utils.deterministic.fill_uninitialized_memory=incoming_fill
                    calls.update(mm=0,copy=0,outer_add=0,analytic_zero=0)
                    backend=worker.namespace["private_backend"](None,"BF16")
                    scoped=worker.ManualScope(backend,Torch,rank=card,mode="candidate")
                    D,KV=(256,16) if scope=="local" else (512,4)
                    q,k=Descriptor((1,32,1924,D)),Descriptor((1,KV,1924,D));v=Descriptor(k.shape);go=Descriptor((1,1924,32,D))
                    for step in (0,1):
                        if step:scoped.set_step(1,0,"b"*64,"a"*64,417)
                        with scoped.region("forward"):backend.forward(q,k,v)
                        with scoped.region("backward"):backend.vjp(q,k,v,go)
                    report=scoped.finish(True)
                    check(scope+str(card)+str(incoming_fill)+"_actual_window_factory_Scope_and_all_ledgers",backend._manual_ledger==worker.EXPECTED_LEDGER and backend._pack_ledger==worker.EXPECTED_PACK_LEDGER and backend._fused_ledger==worker.EXPECTED_FUSED_LEDGER and calls["mm"]==worker.EXPECTED_LEDGER["FP32_output_mm"] and report["flags_final"]==[False]*5 and report["empty_fill_final"]==incoming_fill and report["actual_empty_fill_ledger"]==dict(entries=4,completed=4,restored=4,incoming=[incoming_fill]*4,secondary_errors=[]))
                    check(scope+str(card)+str(incoming_fill)+"_actual_shared_TrackedKernel_and_prelude",report["actual_Triton_JIT_ledger"]["calls"]==dict(micro=1,operation=worker.EXPECTED_FUSED_LEDGER["launches"]) and report["actual_Triton_JIT_ledger"]["compiled_specializations"]==3)
                    results.append(dict(scope=scope,card=card,incoming_fill=incoming_fill,mm=calls["mm"],fused=backend._fused_ledger,fill=backend._fill_ledger,strict_regions=report["strict_region_counts"],flags_restored=True,compiled_specializations=3))
                finally:worker.load=real_load
            prior_path=H/(OLD+"operation-"+scope+f"-prepare-runner-gpu{card}-v2.json")
            prior_pin=pin(prior_path);prior=json.loads(prior_path.read_text());prep=copy.deepcopy(prior)
            label=f"sft31_current_attention_generic_fused_pack_{scope}_resume_20261010_gpu{card}_v1"
            output=ROOT/"benchmarks/results/training_perf/gpu_queue/jobs"/label/"worker"
            prep.update(schema="generic_centered_fused_pack_"+scope+"_default_off_operation_prepare_v1",job_label=label,worker_source=workers[scope],candidate_source=core_pin,generic_core_source_proof=core_proof,actual_fused_V2_prepare_ancestor=prior_pin,pointwise_runtime_source=pin(worker.RUNTIME),original_centered_common_forward_source_unchanged=True,source_proof_receipt_path=str(H/(P+"operation-source-proof-v1.json")),prepared_UTC=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),runtime_flags_extra="Owned core fill suppressed only inside each strict FW/VJP and restored to actual incoming value, including False.")
            prep["Triton_JIT_contract"]["cache_directory"]=str(output/"triton-cache")
            prep["root_command"]["argv"][2+1]=str(H/(P+"operation-"+scope+f"-admitted-runner-gpu{card}-v1.json"))
            prep["root_command"]["argv"][-1]=str(output)
            for source in (workers[scope],core_pin,core_proof,pin(H/(P+"guide-v1.md")),pin(H/(P+"proof-v1.py")),pin(Path(__file__).resolve()),old_pin,prior_pin):
                prep["source_sha256"][source["path"]]=source["sha256"]
            generic=load(Path(core_pin["path"]),"source_registry_generic")
            for name,digest in generic.SOURCES.values():prep["source_sha256"][str(H/name)]=digest
            prep["queue_local_source_sha256"]={p:s for p,s in prep["source_sha256"].items() if Path(p).is_relative_to(ROOT)}
            prep["integration_holds"] += ["Actual generic variable-T kernel parity and learner fit remain held; this screen is T1924 only.","Actual shared TrackedKernel compile/PTX/parity, scoped fill restoration and unchanged original precision screens must pass."]
            prep_path=H/(P+"operation-"+scope+f"-prepare-runner-gpu{card}-v1.json")
            preparations[scope+str(card)]=write(prep_path,json.dumps(prep,indent=2,sort_keys=True)+"\n")
    check("no_framework_payload_GPU_or_compile_calls",not any(n=="torch" or n.startswith(("torch.","triton","numpy","safetensors")) for n in sys.modules))
    check("wall_under120s",time.monotonic()-START<120)
    receipt=dict(schema="generic_fused_pack_operation_new_binding_CPU_proof_v1",passed=True,checks_count=len(checks),checks=checks,workers=workers,preparations=preparations,new_factory_Scope_results=results,source_pins=pins,unique_source_metadata_bytes=sum(x["bytes"] for x in pins.values()),wall_seconds=time.monotonic()-START,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,inherited_suites_replayed=0,framework_imports=0,GPU_calls=0,CUDA_compiles=0,tensor_reference_trace_reads=0,qualification={k:False for k in ("numerical","pilot","learner_quality","speedup","sustained","hardware_limit")},standins="Descriptor mm/output shapes, tiny kernel metadata/PTX and unchanged parity prelude used explicit stand-ins. Actual framework API/device parity/fit/timing remain held.")
    write(H/(P+"operation-source-proof-v1.json"),json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps(dict(passed=True,checks_count=len(checks),wall_seconds=receipt["wall_seconds"],unique_source_metadata_bytes=receipt["unique_source_metadata_bytes"],workers=workers,preparations=preparations)))


if __name__ == "__main__":
    run()
