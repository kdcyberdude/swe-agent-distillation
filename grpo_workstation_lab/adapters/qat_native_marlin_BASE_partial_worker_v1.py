"""One initial factory25 load, two same-state cache branches; no restore or step."""
import ast
import inspect
import sys
from types import FunctionType

import qat_native_marlin_short_CPU_cache_partial_worker_v1 as _BASE_template_v1

for name, value in _BASE_template_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _BASE_template_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _BASE_template_v1.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

import qat_native_marlin_BASE_partial_comparison_v1 as benchmark
sys.path.insert(0, str(LAB / 'orchestration'))
import single5090_native_K6_launch_chain_gate_v1 as cycle_gate


def preflight(path):
    path = Path(path).resolve()
    manifest = controls.read_json(path)
    require(path.parent.parent == LAB / 'experiments' and path.parent.name == manifest['id']
        and manifest.get('kind') == 'qat_native_marlin_BASE_partial_parent_v1'
        and re.fullmatch(r'RESUMBASECACHE[A-Z0-9]{1,48}', manifest['id'])
        and manifest['unit'] == 'grpo-lab-' + manifest['id'].lower() + '.service'
        and manifest.get('root_restore_evaluation_authorized') is True,
        'Exact separate ROOT initial BASE diagnostic manifest required')
    require(manifest.get('optimizer_steps') == 0 and manifest.get('optimizer_admission') is False
        and manifest.get('production_admission') is False and manifest.get('exports') == 0
        and manifest.get('candidate_checkpoint_consumption') is False and manifest.get('input_consumption') is False
        and manifest.get('partial_workload') is True and manifest.get('selected_original_calls') == 6
        and manifest.get('selection') == 'first_real_original_call_per_rank'
        and manifest.get('benchmark_mode') == 'historical_initial_BASE_group1_partial_zero_step'
        and manifest.get('comparison_branches') == ['baseline', 'whole_cpu_cache']
        and manifest.get('checkpoint_loads') == 0 and manifest.get('initial_model_loads') == 1
        and manifest.get('gradient_comparison') == 'named_unclipped_gradients_no_new_tolerance'
        and manifest.get('comparison_tolerance') is None and manifest.get('cache_storage_diagnostic') is True,
        'Exact partial zero-step zero-export zero-consumption BASE scope required')
    pins = manifest['source_sha256']
    for relative in pins: controls.pinned(ROOT / relative, pins)
    controls.pinned(__file__, pins)
    cycle_gate.first_cycle_gate(manifest['first_cycle_receipt'])
    native.checkpoint_gate(manifest['current_model_identity'])
    request = manifest['resource_request']
    require(request['host_ram_peak_gib_estimate'] == 160 and request['host_ram_reserve_gib'] == 32
        and request['timeout_seconds'] == 1800, 'Exact bounded192GiB partial diagnostic required')
    paths = [controls.pinned(manifest[name], pins) for name in
        ('benchmark_prepared_rollouts', 'benchmark_provenance', 'benchmark_native_current_values')]
    group = LAB / 'experiments/FRESHHEADK6FASTAPI5BOOT3'
    require(paths == [group / 'prepared_rollouts.json', group / 'preparation_proof.json',
        group / 'native_current_head_values_v1/native_current_values.json'], 'Exact original historical group1 inputs required')
    inputs = benchmark.prepare(*paths)
    require(benchmark.storage.workload_bounds(inputs)['whole_CPU_cache_shape_eligible'],
        'Partial whole CPU cache combined/action bounds exceeded')
    inputs['cache_resource_bounds'] = {'peak_budget_bytes': 160 * 2**30, 'host_reserve_bytes': 32 * 2**30}
    inputs['cache_owner_expectation'] = {'unit': manifest['unit'], 'artifact_root': request['artifact_root']}
    return manifest, {'runtime_contract': {'learning_rate': 1e-5}}, inputs


def load_initial_BASE(manifest, metadata, rank, inputs):
    import torch
    import torch.distributed as dist
    policy = learner.factory.make_policy(learner.BASE)
    policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    policy, _ = learner.factory.init_policy(policy, learner.BASE)
    device = torch.device('cuda', rank)
    optimizer = torch.optim.AdamW((parameter for parameter in policy.parameters() if parameter.requires_grad), lr=1e-5)
    actual_state = state_summary(optimizer.state_dict())
    require(not optimizer.state and actual_state['tensor_count'] == 0,
        'Initial BASE optimizer must have zero accumulated state and no updates')
    for name, parameter in policy.named_parameters():
        if name.endswith('lora_B.weight'):
            local = parameter.to_local() if hasattr(parameter, 'to_local') else parameter
            require(torch.count_nonzero(local).item() == 0, 'Unchanged factory25 initial LoRA B must be zero')
    checksum = learner.adapter_checksum(learner.old.resum.adapter_state(policy))
    gathered = [None] * 6
    dist.all_gather_object(gathered, checksum)
    require(gathered == [checksum] * 6, 'All6 ranks require identical initial factory25 adapter')
    inputs['initial_adapter_sha256'] = checksum
    policy.train()
    return policy, optimizer, device, actual_state


def immutable_inputs(manifest):
    paths = [Path(manifest[name]) for name in ('benchmark_prepared_rollouts', 'benchmark_provenance',
        'benchmark_native_current_values')]
    paths += [Path(manifest['first_cycle_receipt']['path']), Path(manifest['current_model_identity']['path'])]
    return {str(path): controls.digest(controls.pinned(path, manifest['source_sha256'])) for path in paths}


_BASE_changes = {'load': 0, 'evidence': 0}


class InitialReceipts(ast.NodeTransformer):
    def visit_Constant(self, node):
        if node.value == 'prefix': node.value = 'whole_cpu_cache'
        elif node.value == 'checkpoint_loads': node.value = 'initial_model_loads'
        elif node.value == 'published_checkpoint_files_unchanged': node.value = 'historical_input_files_unchanged'
        elif isinstance(node.value, str):
            node.value = node.value.replace('restored', 'initial').replace('checkpoint load', 'initial factory25 load')
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == 'load_checkpoint1':
            _BASE_changes['load'] += 1
            node.func.id = 'load_initial_BASE'
            node.args.append(ast.Name(id='inputs', ctx=ast.Load()))
        return node

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'evidence':
            _BASE_changes['evidence'] += 1
            for name, value in {'initial_BASE_diagnostic': True, 'checkpoint_loads': 0, 'exports': 0,
                'input_consumption': False, 'partial_workload': True, 'selected_original_calls': 6,
                'complete_group_backward': False, 'complete_cycle_verified': False, 'full_K6_speed_qualification': False}.items():
                node.value.keys.append(ast.Constant(name)); node.value.values.append(ast.Constant(value))
        return node


_run_source = _BASE_template_v1._partial_cache_worker_template_v1._short_cache_worker_template_v1.run
_run_tree = ast.parse(inspect.getsource(_run_source))
exec(compile(ast.fix_missing_locations(InitialReceipts().visit(_run_tree)), __file__, 'exec'), globals())
if _BASE_changes != {'load': 1, 'evidence': 1}:
    raise ValueError('Pinned one-load same-state worker structure changed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
