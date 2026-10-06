"""Held full8767 MLP B/optional jointV5/B; original caches/native FW/checkpoints."""
import copy
import time
from types import FunctionType

import actual_MLP_paired_FW_BCB_component_v1 as _mega_previous_source
for _name, _value in vars(_mega_previous_source).items():
    if not _name.startswith('__'):
        globals()[_name] = _value
import qat_native_marlin_megakernel_MLP_pair_v1 as _mega_hook_source
import root_close_actual_persistent_same_CTA_component_v1 as _shape_close

IDENT = 'MLPPAIRMEGAKERNELACTUAL5090V1'
UNIT = 'grpo-lab-mlppairmegakernelactual5090v1.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/actual_MLP_megakernel_pair_BCB_component_v1.json'
CONTRACT = {**_mega_previous_source.CONTRACT, 'MLP_forward': 'original_actor_aligned_gate_then_up_GELU_down',
    'candidate_FW': 'original_separate_native_gate_then_up',
    'backward': 'candidate_optional_joint_same_CTA_V5_two_GEMMs_separate_BF16_round_then_BF16_ADD',
    'megakernel_enabled_by_default': False, 'candidate_kernel_launches_required': 9,
    'actual_same_CTA_closed_component_required_before_CUDA': True}
_SHAPE_PROOF_LINKS = None


def qualified_same_CTA_component():
    out, manifest, owner = _shape_close.immutable_inputs('persistent')
    terminal_path, lease_path = out / 'root_actual_natural_terminal_component_v1.json', out / 'root_actual_exact_lease_closed_v1.json'
    terminal, lease = shared.read_json(terminal_path), shared.read_json(lease_path)
    started, report = shared.read_json(out / 'rank_0_started.json'), shared.read_json(out / 'rank_0_result.json')
    link = lambda path: {'path': str(path), 'sha256': shared.digest(path)}
    outcome = _shape_close.previous.classify('persistent', terminal['actual_systemd_outcome'], started,
        report, manifest, owner, shared.digest(out / 'manifest.json'))
    shared.require(outcome['strict_component_qualified'] is True and terminal['strict_component_qualified'] is True
        and terminal['kind'] == 'ROOT_actual_MLP_component_terminal_v1'
        and lease['kind'] == 'ROOT_actual_MLP_component_lease_closed_v1'
        and terminal['classification'] == 'strict_component_pass' and terminal['actual_exitcode'] == 0
        and terminal['original_owner'] == lease['original_owner'] == owner
        and terminal['helper_sha256'] == '565e9985a18a4a26d21efd940f727586f0d169f36b21328ae34aee6797f93ae3'
        and terminal['actual_report'] == link(out / 'rank_0_result.json') and lease['terminal'] == link(terminal_path)
        and terminal['original_worker_epoch_gone'] is True and terminal['selected_GPU_apps_absent'] is True
        and terminal['service_actions'] == terminal['optimizer_steps'] == 0
        and lease['ended_lease']['id'] == out.name and lease['ended_lease']['ended'] is True
        and lease['ended_lease']['state_at_launch'] == 'ended',
        'Actual source-bound closed V5 M1/1024/575 strict byte proof required before this held integration')
    return {'terminal': link(terminal_path), 'lease_close': link(lease_path), 'result': link(out / 'rank_0_result.json')}


def build_mlp(config, dense, specs, vjp, prepared, *, cache, paired):
    module = _mega_previous_source._mlp_v2_source.build_mlp(config, dense, specs, vjp, prepared)
    meter = {'calls': 0, 'persistent_compute_launches': 0, 'rows': [], 'compiled_shared_bytes': [], 'call_API_seconds': []}
    module._megakernel_meter, module._megakernel_enabled = meter, paired
    if paired:
        def observed(*operands, **options):
            started = time.monotonic()
            result = _mega_hook_source._PAIR_VJP(*operands, **options)
            info = result[-1]
            shared.require(info['persistent_compute_launches'] == 1
                and info['mode'] == 'unqualified_same_CTA_twin_GEMM_candidate', 'Only actual unmodified V5 compute may be counted')
            meter['calls'] += 1; meter['persistent_compute_launches'] += info['persistent_compute_launches']
            meter['rows'].append(operands[0].shape[0]); meter['compiled_shared_bytes'].append(info['compiled_shared_bytes'])
            meter['call_API_seconds'].append(time.monotonic() - started)
            return result
        old = _mega_hook_source.make_megakernel_mlp_forward
        isolated = FunctionType(old.__code__, {**old.__globals__, '_PAIR_VJP': observed}, argdefs=old.__defaults__)
        isolated.__kwdefaults__ = old.__kwdefaults__
        module._original_forward = isolated(cache, prepared, enabled=True)
    return module


def measured(module, input_cpu, cotangent_cpu, device):
    values, timing = _mega_previous_source.measured(module, input_cpu, cotangent_cpu, device)
    meter = copy.deepcopy(module._megakernel_meter)
    is_candidate = module._megakernel_enabled
    shared.require(meter['calls'] == meter['persistent_compute_launches'] == (9 if is_candidate else 0)
        and sorted(meter['rows']) == ([575] + [1024] * 8 if is_candidate else [])
        and len(meter['call_API_seconds']) == len(meter['compiled_shared_bytes']) == meter['calls'],
        'Actual all nine original chunks or zero baseline kernel launches required')
    return values, {**timing, 'actual_megakernel': meter, 'actual_same_CTA_qualification': _SHAPE_PROOF_LINKS,
        'compile_first_launch_and_counter_overheads_inside_measured_backward': True}


for _name in ('preflight', 'memory_snapshot', 'measured_phase', 'execution_gate'):
    _old = getattr(_mega_previous_source, _name)
    _code = _old.__code__.replace(co_consts=tuple(29820 if type(value) is int and value == 29819
        else value.replace('29819', '29820') if isinstance(value, str) else value for value in _old.__code__.co_consts))
    globals()[_name] = FunctionType(_code, {**_old.__globals__, **globals()}, argdefs=_old.__defaults__, closure=_old.__closure__)
_owned_execution_gate = execution_gate


def execution_gate(path):
    global _SHAPE_PROOF_LINKS
    manifest, receipt = _owned_execution_gate(path)
    _SHAPE_PROOF_LINKS = qualified_same_CTA_component()
    return manifest, receipt


run_component = FunctionType(_mega_previous_source.run_component.__code__,
    {**_mega_previous_source.run_component.__globals__, **globals()})
run = FunctionType(_mega_previous_source.run.__code__, {**_mega_previous_source.run.__globals__, '_run': run_component})

if __name__ == '__main__':
    parser = ownership.previous.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True); run(parser.parse_args().manifest)
