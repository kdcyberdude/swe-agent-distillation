import json
from benchmarks.training_perf.restart_20261019_retained import large_sft50_restore_backend10_v4 as guard


def test_deadline_extension_requires_this_boot_and_exact_live_benchmark_controller(tmp_path,monkeypatch):
    job=tmp_path/'job';job.mkdir();proc=tmp_path/'proc';(proc/'sys/kernel/random').mkdir(parents=True)
    (proc/'sys/kernel/random/boot_id').write_text('current');(proc/'7').mkdir()
    monkeypatch.setattr(guard,'D',job);monkeypatch.setattr(guard,'PROC',proc)
    launch=job/'launch.json';launch.write_text(json.dumps(dict(pid=7,boot_id='current')))
    command=proc/'7/cmdline';command.write_bytes(guard.ENTRY.encode()+b'\0--output\0'+str(job/'worker').encode()+b'\0')
    assert guard.active_job()
    alias=tmp_path/'alias';alias.symlink_to(job,target_is_directory=True)
    command.write_bytes(guard.ENTRY.encode()+b'\0--output\0'+str(alias/'worker').encode()+b'\0');assert guard.active_job()
    launch.write_text(json.dumps(dict(pid=7,boot_id='old')));assert not guard.active_job()
    launch.write_text(json.dumps(dict(pid=7,boot_id='current')));command.write_bytes(b'other_worker\0');assert not guard.active_job()
    command.unlink();assert not guard.active_job()
