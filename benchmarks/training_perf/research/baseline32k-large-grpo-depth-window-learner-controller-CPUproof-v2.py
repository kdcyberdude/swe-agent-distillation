"""Real controller parser/worker import to admission frontier, CPU45/no framework."""
import ast
import contextlib
from datetime import datetime,timezone
import dis
import importlib.util
import io
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import FunctionType,SimpleNamespace
root=__import__('baseline32k-large-grpo-depth-window-root-v2')
controller=root.learner_controller
def main():
    root.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45/no GPU visibility')
    signal.alarm(60);start=time.monotonic();checks=[]
    def check(value,label):root.require(value,label);checks.append(label)
    original=controller.window_source.depth_source.main
    check(controller.main.__code__==original.__code__,'Exact whole original controller code; only WORKER namespace route changed')
    expected=dict(original.__globals__,WORKER=controller.WORKER)
    check(controller.main.__globals__==expected,'All actual original controller globals retained, no thin-wrapper dictionary')
    loaded=[instruction.argval for instruction in dis.get_instructions(controller.main) if instruction.opname=='LOAD_GLOBAL']
    check(all(name in expected or name in vars(__import__('builtins')) for name in loaded),'Every actual top-level LOAD_GLOBAL resolves')
    check(controller.WORKER==root.worker.ENTRY and root.worker.PREP.name.endswith('PREP-v2.json')
        and root.worker.AP.name.endswith('admitted-v2.json'),'Correct public controller and new PREP/AP endpoints')
    check(root.worker.run.__code__==root.worker.window_source.run.__code__
        and root.worker.scoped_parity is root.worker.window_source.scoped_parity
        and root.worker.screen is root.worker.window_source.screen,'Whole worker/math/observer/Q protocol unchanged')
    for name in ('admission','queue_sources','rank_leases'):
        function=getattr(root.worker,name)
        check(function.__globals__ is root.worker.capacity_namespace
            and function.__globals__['ENTRY']==root.worker.ENTRY
            and function.__globals__['AP']==root.worker.AP
            and function.__globals__['PREP']==root.worker.PREP,'Actual source/authority/lease helper new namespace '+name)
    argv=list(sys.argv);output=io.StringIO();reached=[]
    class AdmissionFrontier(Exception):pass
    try:
        sys.argv=[str(controller.__file__)]
        with contextlib.redirect_stdout(output):controller.main()
        check('"default_off":true' in output.getvalue(),'Actual public controller default-off parser succeeds')
        with tempfile.TemporaryDirectory(prefix='window-controller2-CPU-') as temp:
            forbidden=Path(temp)/'must-not-create'
            sys.argv=[str(controller.__file__),'--run','--output',str(forbidden)]
            try:controller.window_source.main()
            except NameError as error:check('argparse' in str(error),'Actual retained controller1 startup failure reproduced')
            else:raise AssertionError('Original wrong namespace unexpectedly passed')
            def spec_from_file_location(name,path):
                check(Path(path)==root.worker.ENTRY,'Actual controller --run routes to exact new worker source')
                spec=importlib.util.spec_from_file_location(name,path);original_loader=spec.loader
                def execute(module):
                    original_loader.exec_module(module)
                    check(module.ENTRY==root.worker.ENTRY and module.AP==root.worker.AP and module.PREP==root.worker.PREP,
                        'Real source loader resolves new worker public ENTRY/AP/PREP')
                    tree=ast.parse(__import__('inspect').getsource(controller.main))
                    attributes={node.attr for node in ast.walk(tree) if isinstance(node,ast.Attribute)
                        and isinstance(node.value,ast.Name) and node.value.id=='worker'}
                    check(all(hasattr(module,name) for name in attributes),'Every actually used controller worker attribute exists')
                    check(not module.AP.exists(),'Unminted actual retry2 AP is absent; no CPU authority synthesized')
                    try:module.admission(module.AP)
                    except FileNotFoundError:check(True,'Actual original admission rejects absent retry2 AP')
                    else:raise AssertionError('Unminted actual AP accepted')
                    def boundary(path):
                        check(path==root.worker.AP,'Actual --run calls original new AP endpoint before output/GPU')
                        reached.append(str(path));raise AdmissionFrontier()
                    module.admission=boundary
                spec.loader=SimpleNamespace(create_module=original_loader.create_module,exec_module=execute)
                return spec
            namespace=dict(controller.main.__globals__,importlib=SimpleNamespace(util=SimpleNamespace(
                spec_from_file_location=spec_from_file_location,module_from_spec=importlib.util.module_from_spec)))
            invoke=FunctionType(controller.main.__code__,namespace,controller.main.__name__)
            try:invoke()
            except AdmissionFrontier:pass
            else:raise AssertionError('Actual --run bypassed admission frontier')
            check(len(reached)==1 and not forbidden.exists(),'Actual parser/worker import reaches authority before any output/fork/model')
    finally:sys.argv[:]=argv
    check('torch' not in sys.modules and 'pynvml' not in sys.modules,'No framework/CUDA/NVML imports')
    peak=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024
    check(peak<=512*2**20,'Actual CPU process highwater≤512MiB')
    proof=dict(passed=True,checked_at_UTC=datetime.now(timezone.utc).isoformat(),actual_seconds=time.monotonic()-start,
        peak_RSS_bytes=peak,CPU_affinity=[45],checks=checks,actual_controller_parser_and_source_import_executed=True,
        original_missing_AP_rejection_checked=True,original_controller_code_identity=True,
        authority_frontier_has_CPU_sentinel_not_real_AP=True,actual_GPU_or_authority_dispatch=False,
        framework_imported=False,native_control_reused=True,original_math_changed=False,optimizer_steps=0,
        numerical_qualified=False,training_quality_qualified=False,
        source_sha256={str(path):root.sha(path) for path in root.source_paths()-{root.RETRY_PROOF}})
    root.window_prior.write(root.RETRY_PROOF,proof)
    print(root.prior.json.dumps(dict(passed=True,proof=root.ref(root.RETRY_PROOF),seconds=proof['actual_seconds'])))
if __name__=='__main__':main()
