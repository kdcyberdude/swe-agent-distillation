"""Screen one masked padding key to preserve the native key-block alignment.

The first bounded-key screen changed full BF16 outputs by about0.047% L2.
Its start-WINDOW+1 boundary shifts physical key tiles by one. Keeping that
masked key makes starts multiples of512. Byte identity remains a hypothesis
until tested on both architectures and actual model operands.
"""
import argparse
import hashlib
import json
from pathlib import Path

import large_gspo_prefill_probe as probe

BEFORE = 'return max(0, start - WINDOW + 1), end'
AFTER = 'return max(0, start - WINDOW), end'


def rewrite(source):
    if source.count(BEFORE) != 1 or AFTER in source:
        raise ValueError('Exact bounded-key candidate source required')
    changed = source.replace(BEFORE, AFTER, 1)
    if changed.replace(AFTER, BEFORE, 1) != source:
        raise ValueError('Aligned-key source inverse failed')
    return changed


def prepare(label):
    import gpu_queue
    path = probe.prepare(label)
    directory = path.parent
    candidate = directory/'source/large_gspo_prefill.py'
    original = candidate.read_text()
    changed = rewrite(original)
    candidate.write_text(changed)
    plan_path = directory/'plan.json'
    plan = json.loads(plan_path.read_text())
    plan['key_alignment'] = dict(kept_masked_keys=1, alignment=512,
        original_sha256=hashlib.sha256(original.encode()).hexdigest(),
        candidate_sha256=hashlib.sha256(changed.encode()).hexdigest(), source_inverse=True)
    gpu_queue.write(plan_path, plan)
    manifest = json.loads(path.read_text())
    files = [*map(Path, manifest['source_sha256']), Path(__file__)]
    manifest['source_sha256'] = {str(p):gpu_queue.sha(p) for p in files}
    manifest['decision'] += (' Retain one additional fully masked key so key starts align to original512-token '
        'boundaries. Hypothesis: original key-block reductions may then produce native BF16 bytes while '
        'avoiding masked full-context work. Same all-six represented inputs, FP64 limits and300s bounds. '
        'Full native byte comparison must pass on every length/card to establish synthetic execution '
        'identity; numerical success alone does not establish it. One exact source replacement/inverse '
        'and CPU support/reference checks precede dispatch. Not installed in actor.')
    gpu_queue.validate(manifest)
    gpu_queue.write(path, manifest)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', required=True)
    print(prepare(parser.parse_args().prepare))
