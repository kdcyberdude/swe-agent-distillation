"""Original26-response singleton/MTP4 screen with the validated native cacheA."""
import argparse
import hashlib
import json
from pathlib import Path

import inference_adk_31b_mtp4_isolated_history as base
import inference_adk_31b_mtp4_cache_control as cache

configure, SCREEN = cache.configure, base.screen


def screen(selected, config, directory, worker, *, clock, spec):
    try:
        result = SCREEN(selected, config, directory, worker, clock=clock, spec=spec)
    finally:
        records = []
        normalize = lambda v:{k:x for k,x in v.items() if k not in ('time_taken_ms', 'triton_cache_hash')}
        for row in cache.seed_rows(spec):
            path = directory/row['relative']
            try:
                data = path.read_bytes(); actual = json.loads(data)
                records.append(dict(relative=row['relative'], sha256=hashlib.sha256(data).hexdigest(),
                    value=actual, selected_config_matches=normalize(actual) == normalize(row['value'])))
            except Exception as error:
                records.append(dict(relative=row['relative'], selected_config_matches=False, error=str(error)))
        (directory/'cached_kernel_choices_after_history.json').write_text(json.dumps(records, indent=2)+'\n')
    result['cached_kernel_choices_retained'] = all(r['selected_config_matches'] for r in records)
    result['scope'] += ' Private cacheA is the original passing130config input validated by the coldA/B/A study; full quality and performance remain pending.'
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    if spec.get('cache_control_phase') != 'A1':
        raise ValueError('Only the predeclared validated native cacheA may seed this screen')
    before = base.configure, base.screen
    base.configure, base.screen = configure, screen
    try: return base.run(args, spec)
    finally: base.configure, base.screen = before


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
