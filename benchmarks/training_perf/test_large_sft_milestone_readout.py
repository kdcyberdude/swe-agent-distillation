"""Average milestone keeps strict source/runtime/work/counter/energy gates."""
import json
from pathlib import Path

import pytest
from benchmarks.training_perf import large_sft_milestone_readout as module

UUIDS = [f'gpu{i}' for i in range(6)]


def report():
    start = 1_000_000_000
    metric = dict(MFU_lower_pct=16.0,useful_FLOPs_lower=16,useful_FLOPs_upper=18)
    windows=[dict(index=i,offset_seconds=[i*60,(i+1)*60],full_six_hardware=dict(metric)) for i in range(10)]
    windows[0]['full_six_hardware']['MFU_lower_pct']=8
    bounds=dict(whole_seconds=600,t0_monotonic=start/1e9,complete600_capture=True,records=60,
                unplaced_records=0,compute_GPUs=list(range(6)),reserved_GPUs=list(range(6)),
                whole=dict(full_six_hardware=metric),windows=windows)
    intervals=[(start,start+600_000_000_000)]+[(start+i*60_000_000_000,start+(i+1)*60_000_000_000) for i in range(10)]
    energies=[dict(start_ns=a,end_ns=b,seconds=(b-a)/1e9,boundary_brackets_complete=True,joules_upper=100,
                   per_GPU=[dict(gpu=g,uuid=u,boundary_brackets_complete=True,joules_upper=20) for g,u in enumerate(UUIDS)]) for a,b in intervals]
    counters=[dict(gpu=g,UUID=u,integrity_passed=True,
                   clock_alignment=dict(offset_min_cpu_minus_monotonic_ns=0,offset_max_cpu_minus_monotonic_ns=10),
                   windows=[dict(index=None if i==10 else i,seconds=600 if i==10 else 60,
                                 full_window_counter_coverage=True,DRAM_PCIe_read_write_bytes_upper=[1,2,3]) for i in range(11)]) for g,u in enumerate(UUIDS)]
    return dict(common600=dict(start_ns=start,end_ns=start+600_000_000_000),sustained_MFU=bounds,
                energy600=energies[0],energy_minutes=energies[1:],counters=counters,closed=True,
                source_archive_join=True,mode='sustained',runtime_complete=True,queue_exit_code=0,failures=[],
                ranks=[dict(operation_records_complete=True,capture_complete600=True) for _ in range(6)],
                sustained_15pct_measured=False)


def archived_job(tmp_path):
    sources=tmp_path/'sources';sources.mkdir()
    pins={}
    for path in (module.POLICY,Path(module.reader.__file__),Path(module.__file__)):
        digest=module.reader.sha(path);pins[str(path.resolve())]=digest
        (sources/digest).write_bytes(path.read_bytes())
    (tmp_path/'job.json').write_text(json.dumps(dict(source_sha256=pins)))
    (tmp_path/'launch.json').write_text(json.dumps(dict(uuids=UUIDS)))
    return pins


def test_average16_low_minute8_passes_primary_retains_strict_false(tmp_path,monkeypatch):
    archived_job(tmp_path)
    monkeypatch.setattr(module.reader,'analyze',lambda job:report())
    result=module.analyze(tmp_path)
    assert result['milestone_average15_measured']
    assert not result['legacy_all_ten_minutes15_measured']
    assert not result['sustained_15pct_measured']
    assert len(result['sustained_MFU']['windows'])==10
    assert result['sustained_MFU']['windows'][0]['full_six_hardware']['MFU_lower_pct']==8


@pytest.mark.parametrize('mutate',[
    lambda r:r['sustained_MFU']['whole']['full_six_hardware'].update(useful_FLOPs_upper=None),
    lambda r:r['sustained_MFU']['windows'][3]['full_six_hardware'].update(useful_FLOPs_upper=None),
    lambda r:r['sustained_MFU'].update(complete600_capture=False),
    lambda r:r['sustained_MFU'].update(unplaced_records=1),
    lambda r:r.update(runtime_complete=False),
    lambda r:r.update(queue_exit_code=1),
    lambda r:r['failures'].append(dict(scope='runtime')),
    lambda r:r['counters'][2]['windows'][10].update(full_window_counter_coverage=False),
    lambda r:r['counters'][2]['windows'].pop(),
    lambda r:r['counters'][2]['windows'][3].update(index=4),
    lambda r:r['counters'][2]['clock_alignment'].update(offset_min_cpu_minus_monotonic_ns=20),
    lambda r:r['energy_minutes'][3].update(boundary_brackets_complete=False),
    lambda r:r['energy_minutes'][3].update(start_ns=0),
    lambda r:r['energy600']['per_GPU'][5].update(boundary_brackets_complete=False),
    lambda r:r['energy_minutes'].pop(),
    lambda r:r['common600'].update(end_ns=500),
    lambda r:r['sustained_MFU']['whole']['full_six_hardware'].update(MFU_lower_pct=15),
])
def test_missing_unknown_or_failed_coverage_cannot_pass(mutate):
    value=report();mutate(value)
    passed,error=module.average_gate(value,UUIDS)
    assert not passed


@pytest.mark.parametrize('which',['policy','reader','wrapper'])
@pytest.mark.parametrize('stale',[False,True])
def test_unpinned_or_stale_prelaunch_identity_rejected(tmp_path,which,stale):
    pins=archived_job(tmp_path)
    path={'policy':module.POLICY,'reader':Path(module.reader.__file__),'wrapper':Path(module.__file__)}[which]
    if stale:pins[str(path.resolve())]='0'*64
    else:pins.pop(str(path.resolve()))
    (tmp_path/'job.json').write_text(json.dumps(dict(source_sha256=pins)))
    with pytest.raises(ValueError,match='prelaunch'):
        module.policy_join(tmp_path)


def test_retained_policy_bytes_cannot_be_replaced(tmp_path):
    archived_job(tmp_path)
    (tmp_path/'sources'/module.POLICY_SHA).write_text('{}')
    with pytest.raises(ValueError,match='archive'):
        module.policy_join(tmp_path)
