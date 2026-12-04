"""Ownership polling can slow down without changing sampling or acceptance rules."""
from pathlib import Path
import subprocess

import small_sft62_owner_period_build as build
import small_sft62_owner_period_counters as counters

HERE = Path(__file__).parent


def test_actual_cpp_due_preserves_initial_periodic_and_forced_stop_checks(tmp_path):
    source = tmp_path/'schedule.cpp'
    source.write_text('#include "'+str(build.HEADER)+'"\n#include <cassert>\nint main(){using small_sft62_owner::due;assert(due(10,0,false));assert(!due(999999999,10,false));assert(due(1000000010,10,false));assert(due(11,10,true));}\n')
    binary = tmp_path/'schedule'
    subprocess.run(['c++','-std=c++17',str(source),'-o',str(binary)],timeout=15,check=True)
    subprocess.run([str(binary)],timeout=5,check=True)
    original = (HERE/'research/small_sft50_pm_collector.cpp').read_text()
    changed = build.rewrite(original)
    assert 'PERIOD_NS = 10000000;' in changed
    assert 'std::chrono::milliseconds(100)' in changed and 'rss_gate();' in changed
    assert 'trailing_guard_samples = 1000;' in changed
    assert 'cuptiProfilerHostEvaluateToGpuValues(&eval)' in changed
    assert 'owners(device, allowed);' in changed and 'forced_stop_check' in changed
    assert 'owner_max_gap <= 1500000000' in changed


def test_same_model_and_full_parent_owner_and_counter_guards(tmp_path):
    function = counters.configure(build=tmp_path,extension=tmp_path/'unused.so')
    assert function.__globals__['_WORKER'].name == 'small_sft62_all_rms_observed_worker.py'
    source = counters.controller_source()
    assert 'if not released:\n                    snapshot' not in source
    assert 'base.owner_gate(snapshot, rank, graphics[rank], pids)' in source
    assert 'process.wait(timeout=45)' in source and 'time.sleep(15)' in source
