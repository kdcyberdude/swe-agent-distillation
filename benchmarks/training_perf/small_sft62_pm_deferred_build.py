"""Rebuild unchanged sampling/validation with CPU metric evaluation after Stop."""
import hashlib
import json
from pathlib import Path

import small_sft62_pm_build as original

HEADER = Path(__file__).with_name('small_sft62_pm_deferred.h')


def rewrite(source):
    begin = '        uint64_t current_mapping_previous_start = 0, current_mapping_previous_end = 0;\n'
    end = '            observed_metrics.push_back(values); previous_observed_end = sample.endTimestamp;\n        }\n'
    if source.count(begin) != 1 or source.count(end) != 1:
        raise ValueError('One original online observation block required')
    start = source.index(begin);stop = source.index(end,start)+len(end)
    block = source[start:stop]
    wrapped = ('        if (small_sft62_pm::observe_batch(ready, stopped,\n'
               '                decode.decodeStopReason == CUPTI_PM_SAMPLING_DECODE_STOP_REASON_END_OF_RECORDS)) {\n'
               +block+'        }\n')
    include = '#include "'+str(HEADER)+'"\n'
    changed = include+source[:start]+wrapped+source[stop:]
    if changed.removeprefix(include).replace(wrapped,block,1) != source:
        raise ValueError('Original sampling/validation source inverse failed')
    return changed


if __name__ == '__main__':
    text = Path(original.__file__).read_text()
    edits = [('    shutil.copyfile(source, generated)',
              '    generated.write_text(_rewrite(source.read_text()))'),
             ('    if sha(source) != sha(generated):',
              '    if _rewrite(source.read_text()) != generated.read_text():')]
    for before,after in edits:
        if text.count(before) != 1:
            raise ValueError('Original CPU builder seam changed: '+before)
        text = text.replace(before,after,1)
    scope = dict(__name__='__main__',__file__=str(Path(__file__)),_rewrite=rewrite)
    exec(compile(text,__file__+':CPU_build','exec'),scope)
    output = scope['a'].output
    path = output/'result.json';proof = json.loads(path.read_text())
    proof.update(generated_source_sha256=hashlib.sha256((output/'collector.cpp').read_bytes()).hexdigest(),
        deferred_header_sha256=hashlib.sha256(HEADER.read_bytes()).hexdigest(),
        observation_schedule='First ready guard and fully stopped/drained image; retain every sample ID and all original final checks.',
        sampling_period_ns=10000000,decode_poll_ms=100,device_collection_attempts=0)
    path.write_text(json.dumps(proof,indent=2)+'\n')
