"""Strict GPU owner evidence: NVML before fresh ancestry; no foreign exemptions."""
from e2b_actor_density_v1 import LAB, sample, tree, require, write


def check_owners(parent, indices, baseline, output, *, sampler=sample, process_tree=tree):
    snapshot = sampler(LAB)
    processes = process_tree(parent)
    graphics = {i: {o['pid'] for o in baseline['gpus'][i]['owners'] if o['type'] == 'G'} for i in indices}
    unexpected = [{'gpu': i, 'owner': owner} for i in indices for owner in snapshot['gpus'][i]['owners']
        if owner['pid'] not in processes and not (owner['type'] == 'G' and owner['pid'] in graphics[i])]
    if unexpected:
        write(output / 'owner-rejection.json', {'unexpected_owners': unexpected, 'snapshot': snapshot,
            'fresh_descendant_start_identities': processes, 'parent_pid': parent,
            'sampling_order': 'nvidia-smi -> fresh /proc descendant identities',
            'scope': 'Exact unexpected owners retained; no owner exempted or presumed harmless'})
    require(not unexpected, 'Foreign or unverifiable GPU owner appeared; exact evidence retained')
    return snapshot, processes
