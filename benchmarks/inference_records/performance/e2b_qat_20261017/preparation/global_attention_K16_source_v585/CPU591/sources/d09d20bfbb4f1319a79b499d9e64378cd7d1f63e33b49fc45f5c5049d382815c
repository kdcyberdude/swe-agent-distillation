"""Use the unchanged independent operation audit with K16 names and namespaces."""
import argparse
import inspect
import json
from pathlib import Path

import inference_adk_qat_global_vo_closure as original


def namespace():
    source = inspect.getsource(original)
    changes = [('value-split operation attempts','full-value KV16 operation attempts'),
        ('VO256','K16'), ('global_attention_split_source_v570','global_attention_K16_source_v585'),
        ('v577','v590'), ('runs_global_VO_','runs_global_K16_'),
        ('e2b-vo-close-','e2b-k16-close-'), ('v579','v591')]
    modified = source
    for old,new in changes:
        assert old in modified,old
        modified = modified.replace(old,new)
    inverse = modified
    for old,new in reversed(changes):
        assert new in inverse,new
        inverse = inverse.replace(new,old)
    assert inverse == source
    result = dict(__file__=__file__,__name__='full_value_K16_audit')
    exec(compile(modified,'<unchanged-independent-full-value-K16-audit>','exec'),result)
    return result


derived = namespace()
for symbol in ('BACKENDS','STATES','LABELS','read','sha','verify_inputs','same',
               'timing_ratios','numeric_worker','close'):
    globals()[symbol] = derived[symbol]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    print(json.dumps(numeric_worker())) if args.worker else close(args.output)
