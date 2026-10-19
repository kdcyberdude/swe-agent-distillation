"""Fresh native/head-pair/native seven-update bracket with original screens."""
from pathlib import Path

import small_sft_projection_bracket as parent
from small_sft_head_pair_cohort import PARTNERS


def inspect(folder, cached):
    report = parent.inspect(folder,cached=False)
    if cached:
        n = 7*(parent.UPDATES+1)
        for rank in range(6):
            value = parent.read(folder/f'rank{rank}.head-pair.json')
            assert value['passed'] and value['provider_build_restored'] and value['destroy_process_group_restored']
            assert value['default_group_destroy_calls'] == 1 and value['closed_before_default_group_destroy']
            assert value['forwards'] == value['backwards'] == n and value['peak_contexts'] == 7
            assert value['live_contexts'] == value['abandoned_contexts'] == 0 and value['closed']
            assert value['own_length'] == parent.controls.TOKENS[rank] and value['peer_length'] == parent.controls.TOKENS[PARTNERS[rank]]
            assert value['scratch_max_length'] == max(value['own_length'],value['peer_length'])
            assert set(value['scratch_shapes']) == {'scratch','dk','dv'}
            assert value['combined_peak_upper_bytes'] <= value['cap_bytes'] == (23 if rank in (2,3,4) else 30)*2**30
            assert value['OOMs'] == value['allocator_retries'] == 0
            wire = value['wire']
            sends,receives = ((2*n,3*n) if rank in (2,3,4) else (3*n,2*n))
            assert wire['sends'] == wire['completed_sends'] == sends
            assert wire['receives'] == wire['completed_receives'] == receives
            assert wire['progress_workers_closed']
            ipc = wire['IPC']
            assert ipc['allocated_peak_bytes'] == 128*2**20 and ipc['allocated_live_bytes'] == ipc['live_imports'] == 0
            assert ipc['imports_opened'] == ipc['imports_closed'] == ipc['allocations_freed'] == 1
            report['ranks'][rank]['peer_attention'] = value
    return report


def controller(source):
    before,after = "'small_sft_projection_cache_run.py'","'small_sft_head_pair_model_run.py'"
    assert source.count(before) == 1
    changed = source.replace(before,after,1)
    assert changed.replace(after,before,1) == source
    marker = "if __name__ == '__main__':\n"
    assert changed.count(marker) == 1
    return marker+changed.split(marker,1)[1]


if __name__ == '__main__':
    scope = {**vars(parent),'__name__':'__main__','__file__':__file__,'__doc__':__doc__,'inspect':inspect}
    exec(compile(controller(Path(parent.__file__).read_text()),__file__+':controller','exec'),scope)
