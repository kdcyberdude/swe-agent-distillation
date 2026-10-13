import json
import os
from pathlib import Path

import pytest

import large_sft_control_recovery as recovery
import large_sft_quality_variant_pair as variant


def write(path, value):
    path.write_text(json.dumps(value))


def fixture(tmp_path):
    job = tmp_path / recovery.LABEL
    output = job / 'worker'; output.mkdir(parents=True)
    (job / 'sources').mkdir()
    receipt = dict(label=recovery.LABEL, exit_code=1, reason='completed', timed_out=False,
                   gpus=list(range(6)), wall_seconds=100)
    write(job / 'receipt.json', receipt)
    summary = dict(passed=False, error='StopIteration: ', energy_capture_error=None,
                   attention='native', mode='pilot', collector_exit_codes={}, exit_codes=[-9],
                   seconds=99, peak_trainer_rss_bytes=100)
    write(output / 'summary.json', summary)
    runner = '\n'*265 + recovery.RSS_LINE + '\n'
    import hashlib
    digest = hashlib.sha256(runner.encode()).hexdigest()
    (job / 'sources' / digest).write_text(runner)
    write(job / 'job.json', dict(source_sha256={'/repo/large_sft_run.py':digest}, max_ram_gib=4))
    trace = []
    for rank in range(6):
        write(output / f'rank{rank}.result.json', dict(rank=rank, cleanup_complete=True,
            optimizer_steps=3, all220_LoRA_gradients=True, rows=[{}]*4, raw_gathers=480, elapsed_seconds=98))
        write(output / f'rank{rank}.boot.json', dict(pid=rank+100))
        prefix = f'kd:{rank+100}:{rank+100} [{rank}] NCCL INFO '
        trace.extend([prefix+f'comm 0x1 rank {rank} nranks 6 cudaDev {rank} busId 1000 - Destroy COMPLETE']*2)
        trace.append(prefix+'ENV/Plugin: Closing env plugin ncclEnvDefault')
    (output / 'torchrun.log').write_text('\n'.join(trace))
    write(output / 'quality.json', dict(per_rank=[dict(training_state_preserved=True) for _ in range(6)]))
    for path in output.glob('rank*.result.json'):
        os.utime(path, ns=(1_000_000_000,1_000_000_000))
    os.utime(output / 'quality.json',ns=(1_000_000_000,1_000_000_000))
    os.utime(output / 'summary.json',ns=(2_000_000_000,2_000_000_000))
    (job / 'log.txt').write_text('Traceback (most recent call last):\nline 266, in controller\n'+recovery.RSS_LINE+'\nStopIteration\n')
    os.utime(job / 'log.txt',ns=(3_000_000_000,3_000_000_000))
    return job


def test_recognized_failure_preserves_failed_exit(tmp_path):
    job = fixture(tmp_path)
    result = recovery.audit(job)
    assert result['trailing_failure_recovered']
    assert result['controller_exit_success'] is False
    assert json.loads((job/'receipt.json').read_text())['exit_code'] == 1


@pytest.mark.parametrize('failure', ['timeout','rank','closure','energy','late'])
def test_reject_evidence_gap(tmp_path, failure):
    job = fixture(tmp_path)
    if failure == 'timeout':
        p=job/'receipt.json';d=json.loads(p.read_text());d['timed_out']=True;write(p,d)
    elif failure == 'rank':
        p=job/'worker/rank4.result.json';d=json.loads(p.read_text());d['cleanup_complete']=False;write(p,d)
    elif failure == 'closure':
        (job/'worker/torchrun.log').write_text('')
    elif failure == 'energy':
        p=job/'worker/summary.json';d=json.loads(p.read_text());d['energy_capture_error']='failed';write(p,d)
    else:
        os.utime(job/'worker/rank3.result.json',ns=(4_000_000_000,4_000_000_000))
    with pytest.raises(ValueError): recovery.audit(job)


def test_exact_rss_and_selector_transform(tmp_path):
    source=variant.ENUM_BEFORE+variant.MAP_BEFORE+'def check_rank_lease(output, plan):\n'+variant.RSS_BEFORE
    changed=variant.add_controller_rss(variant.add_selectors(source))
    assert variant.ENUM_AFTER in changed and variant.MAP_AFTER in changed
    assert variant.RSS_HELPER in changed and variant.RSS_AFTER in changed
    with pytest.raises(ValueError): variant.add_controller_rss(changed)
