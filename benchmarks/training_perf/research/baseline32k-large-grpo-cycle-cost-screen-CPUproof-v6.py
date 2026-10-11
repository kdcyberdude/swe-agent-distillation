"""Actual no-grad eval guard and dispatch contracts; no tensor/runtime qualification."""
import ast,copy,inspect,json,sys
from collections import UserDict
from pathlib import Path
from types import CodeType,FunctionType,SimpleNamespace

prior=__import__('baseline32k-large-grpo-cycle-cost-screen-CPUproof-v5')

def setup_checks(worker):
    grad=SimpleNamespace(enabled=False)
    sys.modules['torch']=SimpleNamespace(is_grad_enabled=lambda:grad.enabled)
    path=worker.HERE/'baseline32k-large-unused-kv-v1.py'
    original=worker.prior.load(path,'CPU_original_unused_KV')
    revised=worker.load(path,'CPU_revised_unused_KV')
    assert revised.routed_binding_source.replace(revised.after_guard,revised.before_guard)==revised.original_binding_source
    layers=[SimpleNamespace(self_attn=SimpleNamespace(layer_idx=i,is_kv_shared_layer=False,store_full_length_kv=i in (58,59)),gradient_checkpointing=True) for i in range(60)]
    model=SimpleNamespace(training=False,config=SimpleNamespace(num_kv_shared_layers=0,num_hidden_layers=60),layers=layers)
    policy=SimpleNamespace(text_model=model)
    checks=[]
    def reject(context,label):
        try:
            with context:raise AssertionError('Guard must reject '+label)
        except ValueError:checks.append(label)
    try:
        reject(original.binding(policy,enabled=True),'actual_source5_eval_no_grad_reproduced')
        for training,enabled_grad in ((False,False),(True,False),(True,True)):
            model.training,grad.enabled=training,enabled_grad
            with revised.binding(policy,enabled=True):
                assert not layers[58].self_attn.store_full_length_kv and not layers[59].self_attn.store_full_length_kv
            assert layers[58].self_attn.store_full_length_kv and layers[59].self_attn.store_full_length_kv
            checks.append('actual_unused_KV_entry_restoration_'+str((training,enabled_grad)))
        model.training=False;grad.enabled=True
        reject(revised.binding(policy,enabled=True),'eval_with_grad_rejected')
        grad.enabled=False
        reject(revised.binding(policy,enabled=False),'defaultoff_rejected')
        model.config.num_kv_shared_layers=1
        reject(revised.binding(policy,enabled=True),'shared_KV_rejected');model.config.num_kv_shared_layers=0
        layers[0].self_attn.is_kv_shared_layer=True
        reject(revised.binding(policy,enabled=True),'individual_shared_KV_rejected');layers[0].self_attn.is_kv_shared_layer=False
        model.layers=layers[:-1]
        reject(revised.binding(policy,enabled=True),'non60_layers_rejected');model.layers=layers
        layers[0].self_attn.store_full_length_kv=True
        reject(revised.binding(policy,enabled=True),'foreign_KV_store_rejected');layers[0].self_attn.store_full_length_kv=False
        try:
            with revised.binding(policy,enabled=True):raise LookupError('CPU body failure')
        except LookupError:pass
        assert layers[58].self_attn.store_full_length_kv and layers[59].self_attn.store_full_length_kv
        checks.append('actual_unused_KV_failure_finally_restores')
        # Execute the actual privately bound grouped forward until its first
        # checkpoint call. Operands are CPU metadata; no decoder arithmetic runs.
        grouped_path=worker.HERE/'sft31-32k-context-resume-20261011-grouped-native-forward-v1.py'
        ns={'torch':sys.modules['torch'],'UserDict':UserDict}
        exec(compile(grouped_path.read_text(),str(grouped_path),'exec'),ns)
        scheduler=worker.load(worker.HERE/'grpo-fullcycle-large-default-20261011-fullmodel-v1.py','CPU_actual_scheduler')
        class FirstCheckpoint(Exception):pass
        def checkpoint(*args,**kwargs):raise FirstCheckpoint()
        bound=scheduler.bind_grouped_forward(ns['forward'],checkpoint,enabled=True)
        model.hidden_size_per_layer_input=0;model.unique_layer_types=[]
        operands=dict(input_ids=None,inputs_embeds=SimpleNamespace(shape=(1,1463,5376)),position_ids=object(),attention_mask={},use_cache=False)
        for enabled_grad in (False,True):
            grad.enabled=enabled_grad
            try:bound(model,**operands)
            except FirstCheckpoint:
                assert not enabled_grad;checks.append('actual_bound_grouped_eval_no_grad_reaches_first_checkpoint')
            except ValueError:
                assert enabled_grad;checks.append('actual_bound_grouped_eval_with_grad_rejected')
            else:raise AssertionError('Stop before arithmetic')
    finally:sys.modules.pop('torch')
    # Every protected field of the real existing PREP5 is exercised with the
    # actual unchanged validator. A CPU contract clone carries no new authority.
    prep=worker.read(worker.HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v5.json')
    plan=copy.deepcopy(prep);plan.update(default_off=False,dispatch_allowed=True,
        root_admission={'review':{'CPU_contract_only':True},'attempt_id':'0'*32,'admitted':True})
    assert worker.validate_plan(prep,plan) is plan
    mutations=0
    for section in ('operation','original_update','cost'):
        for key,value in prep[section].items():
            bad=copy.deepcopy(plan);bad[section][key]='CPU_changed_none' if value is None else None
            try:worker.validate_plan(prep,bad)
            except ValueError:mutations+=1
            else:raise AssertionError('Unprotected '+section+'.'+key)
    checks.append('all_actual_protected_operation_update_cost_fields_rejected_'+str(mutations))
    assert worker.screen is worker.prior.screen and worker.scoped_parity is worker.prior.scoped_parity
    assert worker.canonical_first is worker.prior.canonical_first and worker.operation is worker.prior.operation
    # Actual resident execution contains no additional training-mode guard;
    # norm/attention bindings retain their original source and runtime checks.
    resident=(worker.HERE/'baseline32k-large-grpo-cycle-resident-v1.py').read_text()
    assert "backward = torch.is_grad_enabled()" in resident and 'model.training' not in resident
    norm=(worker.HERE/'grpo-fullcycle-root-default-20261011-norm-retirement-v1.py').read_text()
    assert '.training' not in norm
    return checks

def route(code):
    def item(value):
        if isinstance(value,CodeType):return route(value)
        if isinstance(value,tuple):return tuple(item(part) for part in value)
        return value.replace('cost-screen-worker-v5','cost-screen-worker-v6').replace('cost-screen-controller-v5','cost-screen-controller-v6').replace('cost-screen-root-v5','cost-screen-root-v6').replace('AP5_admission_fixture','AP6_admission_fixture').replace('ENTRY5_PREP5_AP5_WORKER5','ENTRY6_PREP6_AP6_WORKER6').replace('CPUproof_v5','CPUproof_v6').replace('actual_worker5_source_loaded','actual_worker6_source_loaded') if isinstance(value,str) else value
    return code.replace(co_consts=tuple(item(value) for value in code.co_consts))
source=prior.source.replace('    original_path=HERE/', '    actual_setup_checks=setup_checks(worker)\n    original_path=HERE/',1)
source=source.replace("        schema='original_cost_controller_interface_CPUproof_v3'", "        schema='original_cost_controller_interface_CPUproof_v3'")
source=source.replace("        temporary_files_removed=True,", "        actual_setup_guards=actual_setup_checks,\n        tensor_forward_and_GPU_runtime_exercised=False,\n        temporary_files_removed=True,")
ns=dict(prior.namespace,__file__=__file__,setup_checks=setup_checks)
exec(compile(ast.parse(source),__file__+':actual_setup_contracts','exec'),ns)
main=FunctionType(route(prior.routed(ns['main'].__code__)),ns,'main')
if __name__=='__main__':main()
