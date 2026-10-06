"""Existing exact one-load no-step worker; original V4 geometry in both branches."""
from types import FunctionType

import exact_prefix_factory25_same_state_worker_v1 as _short_cache_worker_template_v1

for name, value in _short_cache_worker_template_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value


def _cache_labels(value):
    if isinstance(value, tuple): return tuple(_cache_labels(item) for item in value)
    return 'whole_cpu_cache' if value == 'prefix' else value


for name, value in _short_cache_worker_template_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _short_cache_worker_template_v1.__dict__:
        function = FunctionType(value.__code__.replace(co_consts=tuple(_cache_labels(item)
            for item in value.__code__.co_consts)), globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

import qat_native_marlin_short_CPU_cache_comparison_v1 as benchmark
_comparison_preflight = preflight


def preflight(path):
    manifest, metadata, inputs = _comparison_preflight(path)
    request = manifest['resource_request']
    require(manifest.get('cache_storage_diagnostic') is True
        and request['host_ram_peak_gib_estimate'] == 160 and request['host_ram_reserve_gib'] == 32,
        'Exact160GiB peak plus32GiB reserve diagnostic required')
    bounds = benchmark.storage.workload_bounds(inputs)
    require(bounds['whole_CPU_cache_shape_eligible'], 'Whole CPU cache diagnostic only admits combined<=16384/actions<=8192')
    inputs['cache_resource_bounds'] = {'peak_budget_bytes': 160 * 2**30, 'host_reserve_bytes': 32 * 2**30}
    inputs['cache_owner_expectation'] = {'unit': manifest['unit'], 'artifact_root': request['artifact_root']}
    return manifest, metadata, inputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
