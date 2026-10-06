"""ROOT-only natural retirement of the held full-MLP joint-V5 probe; default dry."""
from types import FunctionType
import root_close_actual_MLP_paired_FW_component_v1 as previous

PRESETS = {'mlp': ('MLPPAIRMEGAKERNELACTUAL5090V1', 'actual_MLP_megakernel_pair_BCB_v1',
    '806c1213652b2f6b61458efc2afd218e77c42069e5e98cd87c5675fb0696b91d')}
_old = previous.immutable_inputs
_code = _old.__code__.replace(co_consts=tuple(value.replace('actual_MLP_paired_FW_BCB_component_v1',
    'actual_MLP_megakernel_pair_BCB_component_v1') if isinstance(value, str) else value for value in _old.__code__.co_consts))
immutable_inputs = FunctionType(_code, {**_old.__globals__, **globals()})


def actual_shape_proof():
    import sys
    sys.path.insert(0, str(previous.previous.LAB / 'adapters'))
    from actual_MLP_megakernel_pair_BCB_component_v1 import qualified_same_CTA_component
    return qualified_same_CTA_component()


def classify(component, properties, started, report, manifest, owner, manifest_sha):
    outcome = previous.classify(component, properties, started, report, manifest, owner, manifest_sha)
    if properties == {'Result': 'success', 'ExecMainStatus': '0'}:
        proof = actual_shape_proof()
        for name, run in report['runs'].items():
            timing = run['timing']; meter = timing['actual_megakernel']; count = 9 if name == 'candidate' else 0
            previous.previous.require(meter['calls'] == meter['persistent_compute_launches'] == count
                and sorted(meter['rows']) == ([575] + [1024] * 8 if count else [])
                and len(meter['compiled_shared_bytes']) == len(meter['call_API_seconds']) == count
                and all(type(value) is int and 0 < value <= 99 * 1024 for value in meter['compiled_shared_bytes'])
                and all(type(value) in (int,float) and 0 <= value < float('inf') for value in meter['call_API_seconds'])
                and timing['actual_same_CTA_qualification'] == proof
                and timing['compile_first_launch_and_counter_overheads_inside_measured_backward'] is True,
                'Actual original nine-chunk joint kernel/counters/closed-shape proof required; baseline launches remain zero')
    return outcome


for _name in ('close', 'main'):
    _old = getattr(previous, _name)
    globals()[_name] = FunctionType(_old.__code__, {**_old.__globals__, **globals()}, argdefs=_old.__defaults__)

if __name__ == '__main__': main()
