"""Original PM collector at100ms with the same prospective ten-second tail."""
import hashlib
import json
from pathlib import Path

import small_sft62_pm_build as original


def rewrite(source):
    edits = [
        ('PERIOD_NS = 10000000;', 'PERIOD_NS = 100000000;'),
        ('trailing_guard_samples = 1000; // Prospectively exclude the newest ten seconds at10ms.',
         'trailing_guard_samples = 100; // Prospectively exclude the newest ten seconds at100ms.'),
        ('the predeclared1000 complete trailing samples', 'the predeclared100 complete trailing samples'),
    ]
    result = source
    for before,after in edits:
        if result.count(before) != 1: raise ValueError('Original cadence seam changed: '+before)
        result = result.replace(before,after,1)
    inverse = result
    for before,after in reversed(edits): inverse = inverse.replace(after,before,1)
    if inverse != source: raise ValueError('Cadence-only inverse failed')
    return result


if __name__ == '__main__':
    text = Path(original.__file__).read_text()
    for before,after in [
        ('    shutil.copyfile(source, generated)', '    generated.write_text(_rewrite(source.read_text()))'),
        ('    if sha(source) != sha(generated):', '    if _rewrite(source.read_text()) != generated.read_text():')]:
        if text.count(before) != 1: raise ValueError('Original builder seam changed')
        text = text.replace(before,after,1)
    scope = dict(__name__='__main__',__file__=__file__,_rewrite=rewrite)
    exec(compile(text,__file__+':build','exec'),scope)
    output = scope['a'].output
    path = output/'result.json';proof = json.loads(path.read_text())
    proof.update(generated_source_sha256=hashlib.sha256((output/'collector.cpp').read_bytes()).hexdigest(),
        sampling_period_ns=100000000,decode_poll_ms=100,trailing_guard_samples=100,
        trailing_guard_ns=10000000000,device_collection_attempts=0,
        scope='Original online observation/decoding/all five metrics/all guards;100ms hardware sample intervals and100 complete trailing samples give the same ten-second excluded guard. Original24CPUrejections passed. No device collection.')
    path.write_text(json.dumps(proof,indent=2)+'\n')
