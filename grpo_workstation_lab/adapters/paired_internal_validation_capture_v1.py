"""Original raw grounded capture for one exact prespecified validation arm."""
import os
from pathlib import Path
import sys
from types import FunctionType

import fresh_grounded_K6_capture_PP1_v1 as source
import native_current_policy_geometry_dispatch_v1 as c
import paired_internal_validation_common_v1 as v

# Original raw HTTP, tokenizer, committed action and grounded-summary writes.
install_capture = FunctionType(source.install_capture.__code__, {**source.__dict__, 'common': c},
    source.install_capture.__name__, source.install_capture.__defaults__, source.install_capture.__closure__)


def main():
    path = Path(os.environ['GRPO_LAB_GROUNDED_K6_MANIFEST']).resolve()
    c.require(path.is_relative_to(c.LAB / 'experiments') and path.name == 'manifest.json', 'Original owned manifest required')
    manifest = v.manifest_gate(c.load(path))
    output = Path(sys.argv[sys.argv.index('--output-dir') + 1]).resolve()
    matching = [row for row in manifest['episodes'] if Path(row['output_directory']) == output]
    c.require(len(matching) == 1 and matching[0]['argv'][1:] == sys.argv and not (output / 'result.json').exists(),
        'Exact fresh prespecified validation command required')
    row = matching[0]
    v.validation_task(row['instance_id'])
    binding = c.validate_binding(manifest['policy_bindings'][row['arm']])
    for name in ('acting', 'summary'): c.service_gate(binding, name)
    install_capture(binding)
    source.frozen.capture3.main()


if __name__ == '__main__': main()
