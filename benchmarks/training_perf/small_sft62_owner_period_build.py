"""Original10ms PM capture; one-second NVML owner queries with measured wall cost."""
import hashlib
import json
from pathlib import Path

import small_sft62_pm_build as original

HEADER = Path(__file__).with_name('small_sft62_owner_period.h')


def rewrite(source):
    edits = [
        ('    uint64_t previous_observed_end = 0;',
         '    uint64_t previous_observed_end = 0;\n    uint64_t owner_last = 0, owner_max_gap = 0, owner_wall = 0, owner_count = 0;'),
        ('        owners(device, allowed); rss_gate();',
         '''        if (small_sft62_owner::due(mono(), owner_last, stopped)) {
            auto owner_begin = mono(); owners(device, allowed);
            if (owner_last) owner_max_gap = std::max(owner_max_gap, owner_begin-owner_last);
            owner_last = owner_begin; owner_wall += mono()-owner_begin; ++owner_count;
        }
        rss_gate();'''),
        ('    require(stopped && !target.started && pending == 0, "Finalization requires Stop and complete drain");',
         '''    require(stopped && !target.started && pending == 0, "Finalization requires Stop and complete drain");
    require(owner_count >= 2 && owner_max_gap <= 1500000000, "One-second owner monitor exceeded its1500ms gap bound");
    std::cout << "{\\"type\\":\\"owner_monitor\\",\\"period_ns\\":1000000000,\\"polls\\":" << owner_count
        << ",\\"total_wall_ns\\":" << owner_wall << ",\\"max_start_gap_ns\\":" << owner_max_gap
        << ",\\"forced_stop_check\\":true,\\"setup_owner_check_unchanged\\":true}\\n" << std::flush;'''),
    ]
    result = source
    for before,after in edits:
        if result.count(before) != 1:raise ValueError('Original owner-only seam changed: '+before)
        result = result.replace(before,after,1)
    inverse = result
    for before,after in reversed(edits):inverse = inverse.replace(after,before,1)
    if inverse != source:raise ValueError('Owner-only source inverse failed')
    return '#include "'+str(HEADER)+'"\n'+result


if __name__ == '__main__':
    text = Path(original.__file__).read_text()
    for before,after in [
        ('    shutil.copyfile(source, generated)','    generated.write_text(_rewrite(source.read_text()))'),
        ('    if sha(source) != sha(generated):','    if _rewrite(source.read_text()) != generated.read_text():')]:
        if text.count(before) != 1:raise ValueError('Original CPU builder seam changed')
        text = text.replace(before,after,1)
    scope = dict(__name__='__main__',__file__=__file__,_rewrite=rewrite)
    exec(compile(text,__file__+':build','exec'),scope)
    output = scope['a'].output;path = output/'result.json';proof = json.loads(path.read_text())
    proof.update(owner_period_ns=1000000000,owner_max_gap_ns=1500000000,sampling_period_ns=10000000,
        decode_poll_ms=100,device_collection_attempts=0,
        generated_source_sha256=hashlib.sha256((output/'collector.cpp').read_bytes()).hexdigest(),
        owner_header_sha256=hashlib.sha256(HEADER.read_bytes()).hexdigest(),
        scope='Original24C++rejections and unchanged10msfive-metric sampling/100msdecode/allbyte/image/timestamp/prefix/cap guards. Only periodicNVMLowner query frequency1Hz instead10Hz; unchanged setup and forcedStop checks, parent1Hz owner checks retained; per-querywalltime/pollgaps retained. CPU-only build.')
    path.write_text(json.dumps(proof,indent=2)+'\n')
