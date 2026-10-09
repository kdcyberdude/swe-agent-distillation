"""Original full-state readout plus all six actual ancestor ownership receipts."""
from datetime import datetime
from pathlib import Path
import os

import sft31_packed_gpu_retention_readout_resume_20261008 as prior
import sft31_packed_gpu_retention_unprofiled_pair_resume_20261008_worker_v1 as worker

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = '115baace53160ad745fffca45143160df1d06b2685ad4c5d574d061ed4e1cf54'
ORIGINAL_BINDING = prior.expected_binding
ORIGINAL_MAIN = prior.main
RAW_ACTUAL_JOB = prior.actual_job
ACTUAL_JOB_ROUTES = (("mf['kind'] == 'diagnostic' and mf['diagnostic_timing'] is True", "mf['kind'] == ('diagnostic' if mf['label'] == 'sft31_packed_gpu_retention_operation_resume_20261008_gpu1_v2' else 'performance') and mf['diagnostic_timing'] is (mf['label'] == 'sft31_packed_gpu_retention_operation_resume_20261008_gpu1_v2')", 1),)
worker.routed(RAW_ACTUAL_JOB, ACTUAL_JOB_ROUTES, vars(prior))
RAW_PAIR = prior.pair
PAIR_ROUTES = (
    ("mf['timeout_seconds'] == 360", "mf['timeout_seconds'] == 630", 1),
    ("result['profiled_repetition'] == 1 and result['diagnostic_timing'] is True", "result['profiled_repetition'] is None and result['diagnostic_timing'] is False", 1),
    ("rows[1]['profiled'] is (rank == 2)", "rows[1]['profiled'] is False", 1),
    ("Profiled complete-update screen is diagnostic.", "Unprofiled one-update pair is a provisional performance screen.", 1),
)
ORIGINAL_PAIR = worker.routed(RAW_PAIR, PAIR_ROUTES, vars(prior))[0]
BINDING_ROUTES = (
    ("    stem = 'sft31-packed-gpu-retention-' + ('operation-' if operation else '') + 'resume-20261008-'",
     "    stem = 'sft31-packed-gpu-retention-operation-resume-20261008-' if operation else 'sft31-packed-gpu-retention-unprofiled-pair-resume-20261008-'", 1),
    ("+ '_v2'", "+ ('_v2' if operation else '_v6')", 1),
    ("stem+'preparation-v1.json'", "stem+('preparation-v1.json')", 1),
    ("stem+'admitted-plan-v2.json'", "stem+('admitted-plan-v2.json' if operation else 'admitted-plan-v1.json')", 1),
    ("'manifest-v2.json' if operation else arm+'-manifest-v2.json'", "'manifest-v2.json' if operation else arm+'-manifest-v1.json'", 1),
)
MAIN_ROUTES = (
    ("    stem = 'sft31-packed-gpu-retention-'+args.phase+'-readout-resume-20261008-'",
     "    stem = 'sft31-packed-gpu-retention-unprofiled-pair-resume-20261008-readout-' if args.phase == 'sft' else 'sft31-packed-gpu-retention-operation-readout-resume-20261008-'", 1),
    ("stem+'admitted-plan-v2.json'", "stem+('admitted-plan-v1.json' if args.phase == 'sft' else 'admitted-plan-v2.json')", 1),
    ("stem+'preparation-v1.json'", "stem+('preparation-v1.json')", 3),
)


def ancestor_contract(value, startup, rank, mode, plan, mf, job, launch):
    expected_source = worker.routed(worker.ORIGINAL_QUEUED, worker.QUEUED_ROUTES, dict(vars(worker.lease)))[1]
    entry = str(Path(worker.__file__).resolve())
    prior.require(startup['rank'] == rank and startup['mode'] == mode
                  and startup['rank_PID'] == value['rank_PID'] and startup['framework_imports'] == startup['GPU_calls'] == 0
                  and startup['entry_sha256'] == value['entry_sha256'] == prior.sha(entry)
                  and startup['original_worker_sha256'] == worker.SOURCE_SHA
                  and startup['lease_helper_sha256'] == worker.LEASE_SHA
                  and startup['plan_sha256'] == value['plan_sha256'] == prior.sha(prior.expected_binding(mode)['admitted_plan']),
                  'Actual pre-Torch rank/mode/source capture')
    prior.require(value['schema'] == 'e2b_queue_ancestor_lease_witness_v1'
                  and value['launch_PID'] == launch['pid'] and value['boot_id'] == launch['boot_id']
                  == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
                  and value['job_sha256'] == launch['job_sha256'] == prior.sha(job / 'job.json')
                  and value['launch_sha256'] == prior.sha(job / 'launch.json') and value['source_closure_exact'] is True
                  and value['conflict_probes_blocked'] == 7 and value['duplicate_lease_acquisition'] is False
                  and value['queued_wrapper_source_sha256'] == expected_source
                  and value['ownership_scope'] == 'Seven OFD FLOCKs on exact direct torchrun ancestor; no rank-local inherited FD claim'
                  and value['resource_projection'] == {key:mf[key] for key in ('cpu_threads','worker_threads','max_ram_gib',
                                                       'timeout_seconds','max_gpu_memory_mib')}, 'Actual source-bound queue ancestor witness')
    from gpu_queue import LAB, UUIDS
    wanted = {str(LAB / 'lease.lock'):'READ', **{str(LAB / 'gpu-leases' / (UUIDS[i]+'.lock')):'WRITE' for i in range(6)}}
    records = value['lease_descriptors']
    prior.require(set(records) == set(wanted) and len({record['fd'] for record in records.values()}) == 7
                  and all(type(record['fd']) is int and record['fd'] >= 0 and type(record['inode']) is int
                          and record['inode'] > 0 and record['device'] >= 0 and record['mode'] == wanted[path]
                          and 'FLOCK' in record['lock'].split() and wanted[path] in record['lock'].split()
                          for path,record in records.items()), 'Seven distinct exact LAB shared/UUID exclusive ancestor locks')
    chain = value['ancestry']
    prior.require(2 <= len(chain) <= 32 and len({row['pid'] for row in chain}) == len(chain)
                  and chain[0]['pid'] == value['rank_PID'] and chain[0]['pid'] > 0 and chain[0]['ppid'] == launch['pid']
                  and chain[0]['pgrp'] == chain[0]['session'] == value['rank_PID'] and chain[0]['state'] not in ('Z','X')
                  and chain[1]['pid'] == chain[1]['pgrp'] == chain[1]['session'] == launch['pid']
                  and chain[1]['state'] not in ('Z','X') and chain[1]['start_ticks'] == value['launch_start_ticks']
                  and all(a['ppid'] == b['pid'] for a,b in zip(chain,chain[1:])), 'Actual distinct rank/direct torchrun parent process identities')
    boot_seconds = int(next(line.split()[1] for line in Path('/proc/stat').read_text().splitlines() if line.startswith('btime ')))
    prior.require(abs(boot_seconds + value['launch_start_ticks']/os.sysconf('SC_CLK_TCK')
                      - datetime.fromisoformat(launch['started_utc']).timestamp()) <= 5, 'Actual launch start ticks/recorded epoch')
    shebang = Path(launch['command'][0]).open().readline().strip()
    prior.require(shebang.startswith('#!') and len(shebang[2:].split()) == 1
                  and value['launch_argv'] == [shebang[2:], *launch['command']]
                  and launch['uuids'] == plan['GPU_UUIDs'] and launch['environment']['CUDA_VISIBLE_DEVICES'].split(',') == plan['GPU_UUIDs']
                  and len(launch['cores']) == mf['cpu_threads'] == 24, 'Exact live argv and all-six UUID/CPU launch witness')


def pair(bindings):
    witnesses = {}
    for mode in ('control','retain'):
        prior.require(bindings[mode] == prior.expected_binding(mode), 'Exact new prospective ownership binding')
        plan,mf,job,_ = prior.actual_job(bindings[mode])
        launch = prior.read(job / 'launch.json')
        observed = []
        for rank in range(6):
            startup = prior.read(job / 'worker' / ('lease-startup-rank'+str(rank)+'.json'))
            runtime = prior.read(job / 'worker' / ('packed-retention-rank'+str(rank)+'.json'))
            value = startup['queue_ancestor_lease_witness']
            prior.require(runtime['queue_ancestor_lease_witness'] == value and 'lease_FDs' not in runtime
                          and runtime['source_sha256'] == plan['source_sha256'], 'Same actual startup/runtime ancestor witness and selected source closure')
            ancestor_contract(value,startup,rank,mode,plan,mf,job,launch)
            observed.append(value)
        prior.require(len({x['rank_PID'] for x in observed}) == 6
                      and len({(x['launch_PID'],x['launch_start_ticks'],x['boot_id']) for x in observed}) == 1
                      and all(x['lease_descriptors'] == observed[0]['lease_descriptors'] for x in observed),
                      'Six distinct real ranks share exactly one actual queue owner and seven lock descriptors')
        witnesses[mode] = {'actual_rank_PIDs':[x['rank_PID'] for x in observed],
                           'launch_PID':observed[0]['launch_PID'], 'seven_ancestor_FLOCKs_verified_per_rank':True}
    result = ORIGINAL_PAIR(bindings)
    result['all_rank_queue_ancestor_ownership'] = witnesses
    result['rank_local_inherited_lease_FDs_claimed'] = False
    return result


def prepared():
    prior.require(prior.sha(SOURCE) == SOURCE_SHA, 'Original full-state/cache readout changed')
    namespace = vars(prior)
    prior.expected_binding = worker.routed(ORIGINAL_BINDING, BINDING_ROUTES, namespace)[0]
    prior.main = worker.routed(ORIGINAL_MAIN, MAIN_ROUTES, namespace)[0]
    prior.pair = pair
    prior.__file__ = str(Path(__file__).resolve())
    return prior


if __name__ == '__main__':
    prepared().main()
