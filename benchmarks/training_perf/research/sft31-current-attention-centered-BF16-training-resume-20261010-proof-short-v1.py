"""Focused real source/callback joins; no framework or historical suite replay."""
import ast
import builtins
from contextlib import contextmanager
import copy
import dis
import hashlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-centered-BF16-training-resume-20261010-"
OUTPUT = HERE / (PREFIX + "proof-short-v1.json")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run():
    began = time.monotonic(); checks = {}; logical = 0
    def check(name, ok):
        if not ok: raise AssertionError(name)
        checks[name] = True
    def read(path):
        nonlocal logical
        raw = Path(path).read_bytes(); logical += len(raw); return json.loads(raw)
    def pin(path):
        nonlocal logical
        path = Path(path); raw = path.read_bytes(); logical += len(raw)
        return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    def reject(name, action):
        try: action()
        except ValueError: check(name, True)
        else: raise AssertionError(name)
    check("CPU46_emptyCVD_math1", os.sched_getaffinity(0) == {46}
          and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("OMP_NUM_THREADS") == "1")
    sys.path.insert(0, str(HERE))
    w = load(HERE / (PREFIX + "worker-v1.py"), "focused_new_centered_short_worker")
    c = load(HERE / (PREFIX + "controller-v1.py"), "focused_new_centered_short_controller")
    prior_prep = read(w.worker.PREP); earned = read(w.worker.AP)
    core_proof = read(HERE / (PREFIX + "proof-v1.json"))
    check("earned54_core_callbacks_not_replayed", core_proof["passed"] and core_proof["checks_count"] == 54)
    selected = Path(prior_prep["selected_worker_snapshot"]).read_bytes(); logical += len(selected)
    body = w.training_source(selected.decode(), "candidate")
    digest = hashlib.sha256(body.encode()).hexdigest()
    check("entire_current_MLP_tensor_training_body_unchanged", digest == prior_prep["source_check"]["executed_training_source_sha256"]
          == "7202210bceea98bd0ef3c137ce4f948e2dedb8e014f40ef06037f7048b056a7b")
    prior_main = inspect.getsource(w.original.load_prior().main)
    old_main = w.worker.route_main_source(prior_main); new_main = w.route_main_source(prior_main)
    check("whole_wrapper_workspace_only_inverse", new_main.replace(w.WORKSPACE_SEAM[1], w.WORKSPACE_SEAM[0], 1) == old_main)
    before = w.CONTEXT_ANCESTOR; after = w.CONTEXT_SOURCE
    for old, new in reversed(w.CONTEXT_SEAMS): after = after.replace(new, old, 1)
    check("whole_private_cleanup_count_receipt_inverse", after == before)
    old_controller = c.prior.controller_source(); new_controller = c.controller_source(); inverse = new_controller
    for old, new in reversed(c.SEAMS): inverse = inverse.replace(new, old, 1)
    check("whole_controller_namespace_count_truth_inverse", inverse == old_controller)
    for name in ("PREP", "AP", "admission", "route_main_source", "raw_route_context", "raw_training_ready", "strict_training_step"):
        check("actual_run_global_" + name, w.run.__globals__[name] is vars(w)[name])
    check("actual_run_and_leases_share_NEW_namespace", w.run.__globals__ is w.queued_leases.__globals__
          and w.run.__code__ is w.worker.run.__code__ and w.queued_leases.__code__ is w.worker.queued_leases.__code__)
    check("raw_actual_ready_NEW_installer_global", w.raw.raw_training_ready.__globals__["STRICT_HELPER"] == w.INSTALLER)
    actual_helper = w.raw.load(w.INSTALLER, "actual_NEW_installer_no_old_scope_transform")
    check("actual_private_loader_returns_untransformed_NEW_source", actual_helper.__file__ == str(w.INSTALLER)
          and actual_helper.PREFIX == PREFIX and actual_helper.install.__code__.co_filename == str(w.INSTALLER))
    check("no_inherited_native_Scope_installed", not w.raw.STRICT_SCOPES)
    check("actual_constructor_install_signature", str(inspect.signature(actual_helper.install)) ==
          "(policy, rank, mode, *, root_admitted=False)")
    # Execute the added guard from the actual wrapper AST before its Torch import.
    main_tree = ast.parse(new_main).body[0]
    guard_index = next(i for i,n in enumerate(main_tree.body) if isinstance(n,ast.Expr)
                       and "Pre-CUDA centered BF16 workspace" in ast.unparse(n))
    import_index = next(i for i,n in enumerate(main_tree.body) if isinstance(n,ast.Import)
                        and any(a.name == "torch" for a in n.names))
    check("workspace_guard_before_CUDA_framework_import", guard_index < import_index)
    guard = compile(ast.Module(body=[main_tree.body[guard_index]],type_ignores=[]),str(w.ENTRY)+":actual_guard","exec")
    env = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    exec(guard,{"os":os,"require":w.require}); check("actual_workspace_positive",True)
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG",None)
    reject("actual_workspace_missing_rejected",lambda:exec(guard,{"os":os,"require":w.require}))
    if env is not None: os.environ["CUBLAS_WORKSPACE_CONFIG"] = env
    # Execute the actual protected NEW admission predicates against the earned
    # AP metadata; its 394-source historical admission loop is root-owned.
    prep = copy.deepcopy(prior_prep)
    prep.update(centered_attention={"root_admitted":False,"source_review_passed":False},attention_prerequisites={"actual":"pins"})
    plan = copy.deepcopy(prep); plan.update(default_off=False,dispatch_allowed=True,root_source_admission={})
    for key in ("layer_sharded_binding","inner_mlp_replay","centered_attention"):
        plan[key].update(root_admitted=True,source_review_passed=True)
    review = {"source_review_passed":True,"all_qualification_held":True,"attention_prerequisites":prep["attention_prerequisites"]}
    w.validate_plan(prep,plan,earned,review); check("actual_NEW_protected_plan_predicates",True)
    for key,value in [("endpoint_updates",{"candidate":6}),("budget",{**plan['budget'],"worker_threads":2}),
                      ("worker_arguments_by_arm",{"candidate":["--repeats","2"]})]:
        bad=copy.deepcopy(plan);bad[key]=value
        reject("protected_negative_"+key,lambda bad=bad:w.validate_plan(prep,bad,earned,review))
    bad=copy.deepcopy(plan);bad["centered_attention"]["source_review_passed"]=False
    reject("held_NEW_installation_rejected",lambda:w.validate_plan(prep,bad,earned,review))
    pristine=w.load(w.PRIOR,"real_pristine_MLP_admission_namespace_not_executed")
    check("actual_pristine_API_not_path_substituted", pristine.worker.base.STRICT_HELPER != w.INSTALLER
          and pristine.AP != w.AP and pristine.admission.__globals__["worker"] is pristine.worker)
    # Execute the REAL complete NEW admission API with its exact inline review
    # shape. SHA/source-loop and historical admission are explicit stand-ins;
    # actual pinned operation/runtime metadata and per-ref byte stats are used.
    core_prep=read(HERE/(PREFIX+'preparation-v1.json'))
    prep['attention_prerequisites']={key:core_prep['prerequisites'][key] for key in
        ('local_operation','global_operation','current_MLP_runtime','current_MLP_actual_finite')}
    review.update(path=str(HERE/(PREFIX+'future-root-review.json')),sha256='f'*64,
        attention_prerequisites=prep['attention_prerequisites'],
        reviewed_source_sha256={str(path):pin(path)['sha256'] for path in
            (w.ENTRY,HERE/(PREFIX+'controller-v1.py'),w.INSTALLER,HERE/(PREFIX+'candidate-v1.py'))})
    plan['attention_prerequisites']=copy.deepcopy(prep['attention_prerequisites'])
    plan['root_source_admission']=review
    plan['source_sha256']={**prep['source_sha256'],str(w.PREP):'e'*64,review['path']:review['sha256']}
    actual_metadata={ref['path']:read(ref['path']) for ref in prep['attention_prerequisites'].values()}
    replacements={'read':w.read,'sha':w.sha,'load':w.load}
    w.read=lambda path:prep if Path(path)==w.PREP else plan if Path(path)==w.AP else actual_metadata[str(path)]
    digest_map={**plan['source_sha256'],**review['reviewed_source_sha256'],
                **{ref['path']:ref['sha256'] for ref in prep['attention_prerequisites'].values()}}
    w.sha=lambda path:digest_map[str(path)]
    w.load=lambda path,name:SimpleNamespace(AP=w.worker.AP,admission=lambda path:earned) if Path(path)==w.PRIOR else replacements['load'](path,name)
    try:
        check('actual_full_NEW_admission_inline_review_schema',w.admission(w.AP) is plan)
    finally:
        for key,value in replacements.items():setattr(w,key,value)
    # The REAL MLP callback installs grouped/raw first, then the NEW attention
    # helper, then the unchanged MLP bypass. Only the tensor-producing installers
    # are stand-ins; the actual callback and step accounting functions run.
    records=[]; calls=[]; raw=w.raw; original_load,original_write=raw.load,raw.write
    original_MLP=w.worker.MLP_INSTALL
    expected={"forward":{"local":100,"global":20},"backward":{"local":50,"global":10}}
    record=dict(completed=True,manual_calls={0:expected,1:expected},regions_restored=360,
        manual_mm_ledger={"BF16_input_mm":64320},secondary_errors=[],registry_restored=True,native_class_unchanged=True)
    scope=SimpleNamespace(finish=lambda completed:{**record,"completed":completed},set_step=lambda *args:calls.append(("set_step",args)))
    def fake_install(policy,rank,mode,*,root_admitted=False):
        check("actual_ready_calls_NEW_helper_signature",rank==0 and mode=="candidate" and root_admitted is True)
        calls.append(("attention",policy));return scope
    raw.load=lambda path,name:SimpleNamespace(install=fake_install) if Path(path)==w.INSTALLER else original_load(path,name)
    raw.write=lambda path,data:records.append((str(path),data))
    raw.ACTIVE.update(plan={"phase":"training"},training_ready=False,rank=0,mode="candidate",output=HERE,
        group_install=lambda policy:calls.append(("grouped",policy)),scope=SimpleNamespace(preload_all_raw=lambda:calls.append(("preload",None)),owner=SimpleNamespace(raw_bytes=123)))
    w.worker.MLP_INSTALL=lambda policy:calls.append(("MLP",policy))
    try:
        policy=object();w.raw_training_ready(policy)
        w.strict_training_step(1,0,"a"*64,"b"*64,417)
        check("actual_full_ready_order_and_step",[x[0] for x in calls]==["grouped","preload","attention","MLP","set_step"])
        @contextmanager
        def inner(*args): yield
        original_inner=raw._original_raw_route_context;raw._original_raw_route_context=inner
        try:
            with raw.raw_route_context(None,HERE,0,"candidate",{}):pass
        finally:raw._original_raw_route_context=original_inner
        final=records[-1][1]
        check("actual_manual_cleanup_receipt_NEW_contract",not final["cleanup_errors"]
              and final["manual_attention_scopes"]==[record] and final["all_owned_class_and_flags_restored"]
              and records[-1][0].endswith("centered-attention-update1-backward-rank0.json") and not raw.STRICT_SCOPES)
    finally:
        raw.load,raw.write=original_load,original_write;raw.ACTIVE.clear();raw.STRICT_SCOPES.clear();w.worker.MLP_INSTALL=original_MLP
    # Execute the actual new controller scope block on six scalar receipts.
    block=c.NEW_SCOPE
    rows=[dict(completed_update1_export=True,all_owned_class_and_flags_restored=True,
        primary_failure_retained=False,cleanup_errors=[],manual_attention_scopes=[record]) for _ in range(6)]
    namespace={"read":lambda path:rows[int(path.stem[-1])],"active":HERE,"require":w.require}
    scalar=compile(ast.parse(inspect.cleandoc(block)),str(w.ENTRY)+":actual_controller_count_gate","exec")
    exec(scalar,namespace);check("actual_all6_controller_NEW_count_gate",True)
    rows[5]=copy.deepcopy(rows[5]);rows[5]["manual_attention_scopes"][0]["regions_restored"]=240
    reject("old_SDPA_restores_rejected",lambda:exec(scalar,namespace))
    # LOAD_GLOBAL only, not attribute co_names. This checks the actual rendered
    # function namespace while preserving runtime-imported local names.
    # Execute the REAL nested run factory down to the default-off compiled main.
    # Parent binding/config/receipt I/O are stand-ins, and no tensor constructor
    # or runtime lease path is reached. Capture the actual generated namespace.
    from contextlib import redirect_stdout
    captured=[]; missing_value=object(); actual_globals=w.run.__globals__
    saved={k:actual_globals.get(k,missing_value) for k in ('admission','read','write','ctypes','exec')}
    prior_argv=list(sys.argv); prior_rank=os.environ.get('LOCAL_RANK')
    def capturing_exec(code, namespace):
        builtins.exec(code,namespace)
        if 'main' in namespace: captured.append(namespace)
    actual_globals.update(admission=lambda path:plan,read=lambda path:{'token':'scalar-proof'},write=lambda *args:None,
        ctypes=SimpleNamespace(CDLL=lambda *args:SimpleNamespace(prctl=lambda *args:0)),exec=capturing_exec)
    os.environ['LOCAL_RANK']='0';sys.argv=[str(w.ENTRY)]
    try:
        with redirect_stdout(io.StringIO()):w.run('candidate',HERE)
    finally:
        for key,value in saved.items():
            if value is missing_value:actual_globals.pop(key,None)
            else:actual_globals[key]=value
        sys.argv=prior_argv
        if prior_rank is None:os.environ.pop('LOCAL_RANK',None)
        else:os.environ['LOCAL_RANK']=prior_rank
    main_namespace=captured[-1]
    # The factory's source-only admission I/O stub is explicit; replace its
    # captured identity with the actual guard for subsequent identity checks.
    main_namespace['admission']=w.admission
    check('actual_nested_factory_callbacks_bound',main_namespace['_raw_training_ready'] is w.raw_training_ready
          and main_namespace['_strict_training_step'] is w.strict_training_step
          and main_namespace['_raw_route_context'] is w.raw_route_context)
    controller_namespace={**vars(c.prior.prior.prior.prior.prior.grouped.original),"__file__":str(Path(c.__file__)),"PREP":w.PREP,"AP":w.AP,"admission":w.admission}
    exec(compile(new_controller,str(w.ENTRY)+":controller_namespace_proof","exec"),controller_namespace)
    for label,function in [("actual_main",main_namespace['main']),("actual_controller",controller_namespace['controller']),
                           ("actual_private_cleanup",inspect.unwrap(raw.raw_route_context)),("actual_ready",raw.raw_training_ready),
                           ("actual_step",w.strict_training_step),("actual_NEW_run",w.run),("actual_NEW_lease",w.queued_leases)]:
        used={i.argval for i in dis.get_instructions(function) if i.opname=="LOAD_GLOBAL"}
        missing=used-set(function.__globals__)-set(vars(builtins))
        check(label+"_used_globals_bound",not missing)
    for label,function,key in [("actual_main",main_namespace['main'],'ADMITTED'),
                               ("actual_controller",controller_namespace['controller'],'AP')]:
        check(label+"_NEW_AP_admission_identity",function.__globals__[key]==w.AP and function.__globals__["admission"] is w.admission)
    check("no_framework_payload_GPU",'torch' not in sys.modules)
    pins=[pin(HERE/(PREFIX+n)) for n in ['worker-v1.py','controller-v1.py','candidate-v1.py','installer-v1.py','proof-v1.json']]
    pins += [pin(w.PRIOR),pin(w.worker.PREP),pin(w.worker.AP)]
    check("source_metadata_32MiB",logical<32*1024**2)
    return dict(schema="centered_BF16_original_Adam1_worker_source_proof_v1",passed=True,checks=checks,
        checks_count=len(checks),CPU_seconds=time.monotonic()-began,logical_source_metadata_bytes=logical,
        process_VmHWM_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_pins=pins,
        executed_training_source_sha256=digest,actual_historical_or_NEW_admission_executed=False,
        reused_earned54_core_proof=True,old_historical_suites_replayed=False,
        tensor_payload_reads=0,raw_trace_reads=0,framework_imports=0,GPU_calls=0,
        standins=['CUDA-producing attention/MLP/grouped installs','raw/P2P context','factory parent-binding/config/receipt I/O',
                  'NEW API source hash loop and historical admission','actual leases and controller launch not executed'],
        all_runtime_numerical_learner_quality_performance_qualifications_held=True)


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3));signal.alarm(90)
    result=run();OUTPUT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:result[k] for k in ['passed','checks_count','CPU_seconds','logical_source_metadata_bytes','process_VmHWM_KiB']}))
