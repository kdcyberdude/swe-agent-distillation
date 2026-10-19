"""Decode all samples online; first-guard and stopped-image evaluation lose none."""
from pathlib import Path
import subprocess

import small_sft62_pm_deferred_build as builder
import small_sft62_all_rms_counters_deferred as controller


def test_real_header_retains_every_sample_once_after_complete_drain(tmp_path):
    source = tmp_path/'schedule.cpp'
    source.write_text('#include "'+str(builder.HEADER)+'"\n'+r'''
#include <cassert>
#include <vector>
int main() {
    struct Batch { int complete; bool stopped, drained; };
    std::vector<Batch> batches{{2,false,false},{5,false,false},{7,true,false},{11,true,true}};
    int cursor=0, online=0; bool ready=false;
    std::vector<int> observed;
    for (auto batch:batches) {
        if (small_sft62_pm::observe_batch(ready,batch.stopped,batch.drained)) {
            for (; cursor<batch.complete; ++cursor) {
                observed.push_back(cursor);
                if (!batch.stopped) ++online;
            }
        }
        if (cursor) ready=true;
        if (batch.stopped && !batch.drained) assert(cursor==2);
    }
    assert(online==2 && cursor==11 && observed.size()==11);
    for (int i=0;i<11;++i) assert(observed[i]==i);
}
''')
    binary = tmp_path/'schedule'
    subprocess.run(['c++','-std=c++17','-O2',str(source),'-o',str(binary)],check=True,timeout=20)
    subprocess.run([str(binary)],check=True,timeout=5)


def test_only_observation_schedule_changes_in_original_collector():
    source = Path(builder.original.__file__).with_name('research').joinpath('small_sft50_pm_collector.cpp').read_text()
    changed = builder.rewrite(source)
    assert changed.count('small_sft62_pm::observe_batch(') == 1
    for critical in ('constexpr uint32_t MAX_SAMPLES = 75000',
                     'std::chrono::milliseconds(100)',
                     'owners(device, allowed); rss_gate();',
                     'accepted_timestamp_gate(index, final_times[index], p, prefix)',
                     'trailing_guard_samples = 1000'):
        assert critical in source and critical in changed
    assert changed.count('cuptiPmSamplingDecodeData(&decode)') == source.count('cuptiPmSamplingDecodeData(&decode)')


def test_original_owner_enforcement_and_all_metrics_still_required(tmp_path):
    source = controller.controller_source()
    compile(source,'deferred-counter-controller','exec')
    assert 'if not released:\n                    snapshot = base.sample(base.LAB)' in source
    assert 'all(process.poll() in (None, 0)' in source
    assert 'Four GiB output limit' in source and '128GiB total process RSS bound' in source
    assert 'process.wait(timeout=120)' in source
    function = controller.configure(build=tmp_path,extension=tmp_path/'unused.so')
    assert function.__globals__['_WORKER'].name == 'small_sft62_all_rms_observed_worker.py'
    for screen in (False,True):
        compile(controller.original.reader_source(screen=screen),'unchanged-five-metric-reader','exec')
