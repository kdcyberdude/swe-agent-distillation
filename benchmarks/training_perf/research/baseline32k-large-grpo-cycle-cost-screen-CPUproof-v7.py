"""Actual inherited setup/selector routes; cost6 measured dependency remains held."""
import ast,inspect
from types import CodeType,FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-CPUproof-v6')
setup_source=inspect.getsource(prior.setup_checks)
before="    assert worker.screen is worker.prior.screen and worker.scoped_parity is worker.prior.scoped_parity\n    assert worker.canonical_first is worker.prior.canonical_first and worker.operation is worker.prior.operation"
after="""    assert worker.screen.__code__ is worker.prior.screen.__code__ and worker.scoped_parity is worker.prior.scoped_parity
    assert worker.operation()['real_owner_ranks']==[0,1] and worker.operation()['native_T2_padding_ranks']==[2,3,4,5]
    try:worker.first_wave6_pass()
    except (ValueError,FileNotFoundError):checks.append('actual_missing_or_failed_cost6_prerequisite_rejected_without_GPU_authority')
    else:checks.append('actual_cost6_prerequisite_present_verified_not_fabricated')"""
assert setup_source.count(before)==1
setup_source=setup_source.replace(before,after).replace("    plan=copy.deepcopy(prep);", "    prep['operation']=worker.operation()\n    plan=copy.deepcopy(prep);")
setup_source=setup_source.replace("    original=worker.prior.load(path,'CPU_original_unused_KV')", "    original=worker.prior.prior.load(path,'CPU_original_unused_KV')")
ns=dict(vars(prior),__file__=__file__)
exec(compile(ast.parse(setup_source),__file__+':actual_original_setup_guards','exec'),ns)
source=prior.source.replace("worker.operation()['real_owner_ranks']==list(range(6)) and worker.operation()['real_call_count']==6", "worker.operation()['real_owner_ranks']==[0,1] and worker.operation()['real_call_count']==2")
source=source.replace("('admission','queue_sources','rank_leases','require','read','sha')", "('rank_leases','require','read','sha')")
source=source.replace("    assert worker.run.__code__ is worker.prior.run.__code__", "    assert worker.screen.__code__ is worker.prior.screen.__code__\n    assert worker.capacity_namespace['admission'] is worker.admission and worker.capacity_namespace['queue_sources'] is worker.queue_sources\n    assert worker.capacity_namespace['_native_admission'].__code__ is worker.prior.admission.__code__\n    assert worker.capacity_namespace['_native_queue_sources'].__code__ is worker.prior.queue_sources.__code__\n    assert worker.run.__code__ is worker.prior.run.__code__")
source=source.replace("    assert worker.routed_screen.replace(worker.new_call,worker.call)==worker.screen_source", "    assert worker.screen.__code__ is worker.prior.screen.__code__")
source=source.replace("    assert worker.routed_parity.replace(worker.new_signature,worker.signature).replace(worker.receipt,'')==worker.parity_source", "    assert worker.scoped_parity is worker.prior.scoped_parity")
ns.update(prior.ns,setup_checks=ns['setup_checks'],__file__=__file__)
exec(compile(ast.parse(source),__file__+':actual_controller_and_dependency_routes','exec'),ns)
def route(code):
    def item(value):
        if isinstance(value,CodeType):return route(value)
        if isinstance(value,tuple):return tuple(item(part) for part in value)
        return value.replace('cost-screen-worker-v6','cost-screen-worker-v7').replace('cost-screen-controller-v6','cost-screen-controller-v7').replace('cost-screen-root-v6','cost-screen-root-v7').replace('AP6_admission_fixture','AP7_admission_fixture').replace('ENTRY6_PREP6_AP6_WORKER6','ENTRY7_PREP7_AP7_WORKER7').replace('CPUproof_v6','CPUproof_v7').replace('actual_worker6_source_loaded','actual_worker7_source_loaded') if isinstance(value,str) else value
    return code.replace(co_consts=tuple(item(value) for value in code.co_consts))
main=FunctionType(route(prior.route(prior.prior.routed(ns['main'].__code__))),ns,'main')
if __name__=='__main__':main()
