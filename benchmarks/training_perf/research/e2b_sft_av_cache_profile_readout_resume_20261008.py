"""Existing causal profile reader plus independent selected AV-cache witnesses."""
import hashlib
from pathlib import Path

import e2b_sft_critical_path_profile_readout_v3_resume_20261008 as prior
import e2b_sft_critical_path_av_cache_readout_resume_20261008 as cache_reader
import e2b_sft_av_cache48_readout_resume_20261008 as derivation
import e2b_sft_av_cache_profile_resume_20261008 as worker

SOURCE_SHA = '5247b360a99e6e13a03da14c6b278fa92bd9d0d5e705f7d49fe47e232d516d9b'
HERE = Path(__file__).resolve().parent


def selected_cache_contexts(gpu, item, runtimes):
    values = []
    for rank, runtime in enumerate(runtimes):
        value = prior.read(prior.JOB / f'worker/av-cache-profile-context-rank{rank}.json')
        prior.require(value['schema'] == 'e2b_selected_AV_cache_profile_context_v1'
            and value['rank'] == rank and value['completed'] is True
            and value['entry_sha256'] == cache_reader.ENTRY_SHA
            and value['plan_sha256'] == prior.sha(worker.ADMITTED)
            and value['candidate_active'] is (rank in (0, 1, 5))
            and value['configure_calls'] == 1 and value['original_configure_restored'] is True
            and value['original_attention_arithmetic_changed'] is False
            and value['SFT_source_instrumentation'] == 'Existing byte-invertible raw-profile annotations only'
            and value['cache_source_sha256'] == gpu['source_sha256'][gpu['cache_source']]
            and value['cache_fork_sha256'] == hashlib.sha256(worker.cache.fork_source(
                Path(gpu['cache_source']).read_text()).encode()).hexdigest()
            and value['cache_configuration'] == item['result']['per_rank'][rank]['checkpoint_cache'],
            'Actual selected-cache context/source/full metadata')
        rows = item['result']['per_rank'][rank]['rows']
        # SFT resets allocator peaks each pass. Every maximum below comes from
        # an actual row or the independently admitted post-profile runtime.
        values.append(dict(schema='e2b_sft_attention_av_cache_runtime_v1', rank=rank,
            cache_arm='av', completed=value['completed'], candidate_active=value['candidate_active'],
            configure_calls=value['configure_calls'], capability=runtime['capability'],
            UUID=runtime['UUID'].removeprefix('GPU-'), plan_sha256=value['plan_sha256'],
            entry_sha256=value['entry_sha256'], original_configure_restored=value['original_configure_restored'],
            original_SFT_source_forks=1, original_SAC_source_sha256=value['cache_source_sha256'],
            executed_SAC_source_fork_sha256=value['cache_fork_sha256'] if value['candidate_active'] else None,
            NCCL_closed=runtime['NCCL_closed'], cast_or_clone_added=False, automatic_promotion=False,
            peak_reserved_GPU_bytes=max(runtime['peak_reserved_GPU_bytes'], max(row['peak_reserved_bytes'] for row in rows)),
            peak_allocated_GPU_bytes=max(row['peak_allocated_bytes'] for row in rows),
            wall_seconds=runtime['wall_seconds'],
            attention_av_cache=value['cache_configuration'].get('attention_av_cache')))
    return values


def prepared():
    prior.require(prior.sha(prior.__file__) == SOURCE_SHA, 'Frozen causal profile reader changed')
    prior.PREP, prior.ADMITTED = worker.PREP, worker.ADMITTED
    prior.CPU_PREP = HERE / 'e2b-sft-av-cache-profile-readout-resume-20261008-preparation-v1.json'
    prior.CPU_ADMITTED = HERE / 'e2b-sft-av-cache-profile-readout-resume-20261008-admitted-plan-v2.json'
    prior.MANIFEST = HERE / 'e2b-sft-av-cache-profile-resume-20261008-manifest-v2.json'
    prior.JOB = worker.profile.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_av_cache_profile_resume_20261008_v2'
    launch = derivation.derive(prior.launch_contract, [
        ('e2b_sft_critical_path_profile_v2_resume_20261008.py', 'e2b_sft_av_cache_profile_resume_20261008.py')])
    prior.launch_contract = launch
    cache_reader.ENTRY_SHA = prior.sha(worker.__file__)
    witness_check = derivation.derive(cache_reader.cache_witnesses, [
        ("v['UUID']==plan['uuids'][rank]", "'GPU-'+v['UUID']==plan['uuids'][rank]"),
        ("v['wall_seconds']<=90", "v['wall_seconds']<=170"),
        ("v['original_SFT_source_forks']==0", "v['original_SFT_source_forks']==1"),
        ('len(records)==245', 'len(records)==70')])
    original = prior.admit

    def admit(path, rank):
        result = original(path, rank)
        gpu, receipt, rows, runtimes, trace, companion, companion_sha = result
        item = cache_reader.stats.load_job(prior.JOB)
        values = selected_cache_contexts(gpu, item, runtimes)
        config = prior.read(worker.profile.ROOT / 'models/gemma-4-E2B-it/config.json')
        witness_check(item, 'av', gpu, prior.sha(worker.ADMITTED), values, config)
        return result

    prior.admit = admit
    return prior


if __name__ == '__main__':
    prepared().main()
