"""ROOT-only natural closure for the fixed8767 paired-FW discriminator; default dry."""
from types import FunctionType
import root_close_actual_MLP_components_v1 as previous

PRESETS = {'mlp': ('MLPPAIREDFWACTUAL5090V1', 'actual_MLP_paired_FW_BCB_v1',
    '9d2c9f903c3752a0e3f4eb53e71af71d3aa2e0a0509bc9eb589faa0f0040e839')}
_old = previous.immutable_inputs
_code = _old.__code__.replace(co_consts=tuple(value.replace('actual_MLP_dense_cache_BCB_component_v3',
    'actual_MLP_paired_FW_BCB_component_v1') if isinstance(value, str) else value for value in _old.__code__.co_consts))
immutable_inputs = FunctionType(_code, {**_old.__globals__, **globals()})


def classify(component, properties, started, report, manifest, owner, manifest_sha):
    outcome = previous.classify(component, properties, started, report, manifest, owner, manifest_sha)
    if properties == {'Result': 'success', 'ExecMainStatus': '0'}:
        previous.require(manifest['component_contract']['all_three_arms_original_cached_dense_VJP'] is True
            and manifest['component_contract']['fresh_dense_cache_per_phase'] is True
            and manifest['component_contract']['actual_M1_layout_check_included'] is False,
            'Only the fixed8767 all-cached paired-FW component may qualify')
        for run in report['runs'].values():
            cache, timing = run['cache_before_clear'], run['timing']
            previous.require(run['cache_empty_after_clear'] is True and cache['copy_calls'] == 3
                and cache['hits'] == 24 and cache['copied_operand_bytes'] == cache['peak_retained_bytes'] == 693633024,
                'Each original cached-VJP arm must have fresh counters and a completed clear')
            previous.require(type(timing['actual_native_FW_calls']) is int and timing['actual_native_FW_calls'] > 0
                and max(timing['peak_allocated_bytes'], timing['peak_reserved_bytes']) <= 4 * 2**30,
                'Actual per-arm native FW count and bounded CUDA peaks required')
    return outcome


for _name in ('close', 'main'):
    _old = getattr(previous, _name)
    globals()[_name] = FunctionType(_old.__code__, {**_old.__globals__, **globals()}, argdefs=_old.__defaults__)

if __name__ == '__main__': main()
