"""Literal review→AP→queue_sources contract in deleted, non-dispatchable CPU fixtures."""
import ast
import copy
import dis
from datetime import datetime,timezone
import inspect
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import CodeType,FunctionType,SimpleNamespace
root=__import__('baseline32k-large-grpo-layer0-attention-seam-learner-root-v2')
def code_identity(code):
    # Compiling an isolated function can place the call NULL on LOAD_ATTR
    # instead of LOAD_GLOBAL for imported modules; argval preserves the same
    # callable and call arguments while excluding this compiler encoding detail.
    return (code.co_names,code.co_varnames,tuple((row.opname,code_identity(row.argval)
        if isinstance(row.argval,CodeType) else row.argval) for row in dis.get_instructions(code)))
def main():
    prior=root.prior;prior.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45/no hardware')
    signal.alarm(60);start=time.monotonic();plan=root.proposal(include_proof=False)
    prior.require(root.worker.screen is root.worker.prior.screen and root.worker.scoped_parity is root.worker.prior.scoped_parity
        and root.worker.load is root.worker.prior.load and root.worker.operation is root.worker.prior.operation,
        'Existing math/control/source functions unchanged; only private path namespace differs')
    prior.require(root.controller.main.__code__ is root.controller.prior.main.__code__
        and root.controller.main.__globals__['WORKER']==root.worker.ENTRY,'Actual unchanged controller/new worker path')
    for key,value in root.worker.prior.capacity_namespace.items():
        if isinstance(value,FunctionType) and value.__globals__ is root.worker.prior.capacity_namespace:
            actual=root.worker.capacity_namespace[key]
            prior.require(actual.__code__ is value.__code__ and actual.__globals__ is root.worker.capacity_namespace,
                'Actual capacity function/path namespace preserved '+key)
    # Transform exactly the constants already changed in the actual routed
    # original function; verify whole-function bytecode/semantic constants first.
    source=inspect.getsource(root.original_admit)
    node=ast.parse(source).body[0]
    class Names(ast.NodeTransformer):
        def visit_Constant(self,node):
            if type(node.value) is int and node.value==900:node.value=90
            elif isinstance(node.value,str):node.value={'root-review-v1.json':'learner-root-review-v2.json',
                'manifest-v1.json':'learner-manifest-v2.json'}.get(node.value,node.value)
            return node
    node=Names().visit(node);whole=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    check=dict(root.namespace);exec(compile(whole,root.original_admit.__code__.co_filename,'exec'),check)
    prior.require(code_identity(check[node.name].__code__)==code_identity(root.original_admit.__code__),
        'Literal actual admission instruction semantics match, including current metadata constants')
    boundary=next(i for i,row in enumerate(node.body) if isinstance(row,ast.Assign)
        and any(isinstance(x,ast.Name) and x.id=='review' for x in row.targets))
    node.body=node.body[boundary:]
    tail=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    additional=prior.read(root.HERE/'baseline32k-large-grpo-capacity-review-v2.json')['additional_source_sha256']
    before_AP=prior.ref(root.worker.prior.AP);before_review=prior.ref(root.HERE/(root.PREFIX+'learner-root-review-v1.json'))
    with tempfile.TemporaryDirectory(prefix=root.PREFIX+'CPU-contract-',dir=root.HERE) as temp:
        folder=Path(temp);AP=folder/'CPU-contract-plan.json';PREP=folder/'CPU-contract-PREP.json'
        # Private queue_sources invokes the ORIGINAL actual review_sources body;
        # temporary plans cannot pass the production worker's exact AP path gate.
        capacity_globals=dict(root.worker.capacity_namespace,AP=AP,PREP=PREP)
        queue=FunctionType(root.worker.queue_sources.__code__,capacity_globals,'queue_sources')
        module=SimpleNamespace(AP=AP,PREP=PREP,validate_plan=root.worker.validate_plan,queue_sources=queue)
        root.write(PREP,plan)
        scope=dict(root.namespace,HERE=folder,module=module,plan=plan,additional=additional,
            sources=plan['source_sha256'],owners={'CPU_contract_fixture':True},disk_free=64*2**30,
            reserve=plan['cost']['passive_observer_disk_reserve_bytes']+plan['cost']['diagnostic_output_reserve_bytes'])
        exec(compile(tail,__file__+':actual_literal_production','exec'),scope)
        returned=scope[node.name]()
        prior.require(set(returned)=={'path','sha256'} and prior.ref(returned['path'])==returned,
            'Actual manifest write returns the correct descriptor')
        admitted=prior.read(AP);descriptor=admitted['root_admission']['review']
        prior.require(set(descriptor)=={'path','sha256'} and prior.ref(descriptor['path'])==descriptor,
            'Literal producer stores a hash-pinned review object, not None')
        manifest=prior.read(returned['path']);pins=root.worker.capacity_namespace['review_sources'](admitted)
        prior.require(manifest['source_sha256'][descriptor['path']]==descriptor['sha256']
            and manifest['source_sha256'][str(AP)]==prior.sha(AP)
            and manifest['source_sha256'][str(PREP)]==prior.sha(PREP)
            and manifest['label']==plan['job_label'] and manifest['timeout_seconds']==90,
            'Actual unchanged review_sources/queue_sources joins literal production and correct current paths/budget')
        try:root.worker.admission(AP)
        except ValueError as error:prior.require('Exact held native group operation AP' in str(error),'CPU fixture must stop at actual AP path boundary')
        else:raise AssertionError('Temporary CPU contract fixture dispatchable as actual authority')
        try:root.worker.capacity_namespace['review_sources'](dict(admitted,root_admission=dict(admitted['root_admission'],review=None)))
        except TypeError:pass
        else:raise AssertionError('Exact original None-review regression not reproduced')
        fields=dict(review_descriptor_roundtrip=True,actual_literal_manifest_source_join=True,
            actual_original_review_sources_endpoint_count=len(pins),CPU_fixture_rejected_by_production_AP_gate=True)
    prior.require(not folder.exists() and prior.ref(root.worker.prior.AP)==before_AP
        and prior.ref(root.HERE/(root.PREFIX+'learner-root-review-v1.json'))==before_review,
        'CPU contract artifacts deleted and failed actual authority preserved')
    prior.require(not root.worker.AP.exists() and not root.worker.PREP.exists()
        and 'torch' not in sys.modules,'No actual new authority/PREP/framework/GPU created by proof')
    proof=dict(passed=True,checked_at_UTC=datetime.now(timezone.utc).isoformat(),actual_seconds=time.monotonic()-start,
        CPU_affinity=[45],GPU_framework_calls=0,torch_imported=False,
        literal_original_production_tail_executed=True,whole_function_instruction_semantics_checked=True,
        actual_no_review_None_guard_reproduced=True,actual_new_root_write_returns_hash_descriptor=True,
        current_queue_label='baseline32k-large-grpo-learner-layer0-attention-seam-v2',**fields,
        root_GPU_lease_or_resource_admission_executed=False,CPU_fixture_authority_not_real_and_deleted=True,
        previous_failed_actual_AP_preserved=before_AP,numerical_qualified=False,training_quality_qualified=False,
        source_sha256={str(p):prior.sha(p) for p in prior.import_closure(__file__)})
    root.write(root.PROOF,proof);print(prior.json.dumps(dict(passed=True,proof=prior.ref(root.PROOF),seconds=proof['actual_seconds'])))
if __name__=='__main__':main()
