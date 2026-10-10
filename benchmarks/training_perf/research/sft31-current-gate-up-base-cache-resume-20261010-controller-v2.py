"""Original-six controller; exact input cache ledger and inherited closure guards."""
import hashlib
import importlib.util
from pathlib import Path

_cache_here=Path(__file__).resolve().parent
_cache_old='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
_cache_new='sft31-current-gate-up-base-cache-resume-20261010-'
_cache_path=_cache_here/(_cache_old+'controller-v4.py')
if hashlib.sha256(_cache_path.read_bytes()).hexdigest()!='4d509ec3f8b1fcd005bffd4e21e99b96abddc27260a0f6d46680790056c66a05':
    raise ValueError('Frozen complete Ready V4 controller')
_spec=importlib.util.spec_from_file_location('cache_original_Ready_V4_controller',_cache_path)
_ready=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_ready)
_cache_source=_ready.worker.seams.change(_ready._ready_source,(
    ("PREFIX = '"+_cache_old+"'","PREFIX = '"+_cache_new+"'"),
    ("worker = load(HERE / (PREFIX + 'worker-v4.py'),","worker = load(HERE / (PREFIX + 'worker-v2.py'),"),
    ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v4.py')","(worker.CB + 'worker-v1.py', PREFIX + 'worker-v2.py')"),
    ("== 2 * c['raw_gathers']","== 2 * c['raw_gathers'] + n + 1"),
    ("    loop = result['measured_loop']","    verify_cache(active,plan,raw,n)\n    loop = result['measured_loop']")))


def verify_cache(active,plan,raw,n):
    require(n==6 and plan['expected_cache_counts']==worker.cache_counts(n),'Original-six cache endpoint')
    c=worker.cache_counts(n)
    for rank,route in enumerate(raw):
        cache=route['stats']['layer_protocol']['gate_up_base_cache']
        require(cache['hits']==cache['misses']==c['hits'] and cache['actual_equal_checks']==c['actual_equal_checks']
            and cache['roles']==c['roles'] and plan['gate_up_base_cache']['cap_bytes_per_rank']==c['max_retained_bytes_per_rank']
            and cache['peak_bytes']<=c['max_retained_bytes_per_rank'] and cache['bytes']==cache['input_bytes']==0
            and cache['unconsumed_retired']==0 and not cache['blocked'] and not cache['failures'],
            'Exact represented-input witnesses, bounded clone retention and successful cache retirement')
        group=worker.read(active/f'GPU-accum-update1-grouped-binding-rank{rank}.json')['stats']['reuse']
        require(group['cached_pairs']==c['cached_grouped_pairs'] and group['cached_equal_checks']==c['hits']
            and group['native_logical_slices_avoided']==c['native_logical_slices_avoided']
            and group['logical_slice_calls']==c['misses'] and group['full_group_GEMMs']==c['full_group_GEMMs']
            and group['sibling_hits']==c['sibling_hits'] and group['source_guard_failures']==0
            and group['input_guard_misses']==0 and group['methods_restored']
            and group['retained_cache_empty_after_close'] and not group['new_VJP_arithmetic'],
            'Two exact cache witnesses replace only native frozen forward; original grouped source and VJP preserved')


exec(compile(_cache_source,__file__+':whole_Ready_V4_cache_controller_inverse','exec'),globals())
