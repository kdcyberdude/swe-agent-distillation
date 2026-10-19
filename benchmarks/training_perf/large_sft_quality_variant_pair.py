"""Compare new attention pilots to an unchanged archived native control.

Reuse every original training/quality gate. Audit archived Python sources with
one narrowly defined runner-selector exception and explicit candidate extras.
"""
import argparse
import inspect
import json
from pathlib import Path

import large_sft_quality_pair as original

VARIANTS = ('fused', 'batched', 'hybrid', 'fast', 'fast512', 'batched_fused', 'hybrid_fused512', 'hybrid_fused1024', 'joined', 'fp16', 'joined_pack', 'joined_pack1024', 'fused_fp16_forward', 'fused_fp16_forward256', 'native_pack')
ENUM_BEFORE = '    assert plan["attention"] in ("native", "fused", "batched", "hybrid")\n'
ENUM_CONTROL = '    assert plan["attention"] in ("native", "fused", "batched", "hybrid", "fast", "fast512", "batched_fused", "hybrid_fused512", "hybrid_fused1024", "joined", "fp16", "joined_pack", "joined_pack1024", "fused_fp16_forward", "fused_fp16_forward256")\n'
ENUM_AFTER = ENUM_CONTROL.replace('"fused_fp16_forward256")', '"fused_fp16_forward256", "native_pack")')
NATIVE_PACK_MAP = '        "native_pack": HERE / "large_sft_native_pack_attention.py",\n'
CONTROL_MAP_END = '        "fused_fp16_forward256": HERE / "large_sft_fused_fp16_forward256_attention.py",\n'
# This archived helper only performs offline comparison; it is not model code.
CONTROL_READER_SHA = '7630da3c609caa20ad05aa4cb41c8ad20de0e7257025a80eb975509aa6ce29f1'
MAP_BEFORE = '        "hybrid": HERE / "large_sft_hybrid_attention.py",\n'
MAP_AFTER = MAP_BEFORE + ('        "fast": HERE / "large_sft_fast_attention.py",\n'
    '        "fast512": HERE / "large_sft_fast512_attention.py",\n'
    '        "batched_fused": HERE / "large_sft_batched_fused_attention.py",\n'
    '        "hybrid_fused512": HERE / "large_sft_hybrid_fused512_attention.py",\n'
    '        "hybrid_fused1024": HERE / "large_sft_hybrid_fused1024_attention.py",\n'
    '        "joined": HERE / "large_sft_joined_attention.py",\n'
    '        "fp16": HERE / "large_sft_fp16_attention.py",\n'
    '        "joined_pack": HERE / "large_sft_joined_pack_attention.py",\n'
    '        "joined_pack1024": HERE / "large_sft_joined_pack1024_attention.py",\n'
    '        "fused_fp16_forward": HERE / "large_sft_fused_fp16_forward_attention.py",\n'
    '        "fused_fp16_forward256": HERE / "large_sft_fused_fp16_forward256_attention.py",\n')
MAP_AFTER += NATIVE_PACK_MAP
EXPECTED_SOURCE = ((ENUM_BEFORE, ENUM_AFTER), (MAP_BEFORE, MAP_AFTER))
RSS_HELPER = '''def process_rss(pid):
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return 0
    return next((int(line.split()[1]) * 1024 for line in status.splitlines()
                 if line.startswith("VmRSS:")), 0)


'''
RSS_BEFORE = '''                path = Path(f"/proc/{boot['pid']}/status")
                if path.exists():
                    rss += next(int(line.split()[1]) * 1024 for line in path.read_text().splitlines() if line.startswith("VmRSS:"))
'''
RSS_AFTER = '''                rss += process_rss(boot["pid"])
'''
EXTRA_NAMES = frozenset({
    'large_sft_quality_variant_pair.py', 'test_large_sft_quality_variant_pair.py',
    'large_sft_control_recovery.py', 'test_large_sft_control_recovery.py', 'test_large_sft_run.py',
    'large_sft_native_pack_forward.py', 'test_large_sft_native_pack_quality.py',
    'large_sft_milestone_readout.py', 'test_large_sft_milestone_readout.py',
    'large_sft_attention_probe.py', 'large_sft_attention_long_probe.py',
    'large_sft_native_chunk_probe.py', 'test_large_sft_batched_attention.py',
    *('large_sft_' + variant + '_' + kind + '.py'
      for variant in ('batched_fused', 'hybrid', 'fast', 'fast512', 'single', 'hybrid_fused512', 'hybrid_fused1024', 'joined', 'fp16', 'joined_pack', 'joined_pack1024', 'joined_pack256', 'fused_fp16_forward', 'fused_fp16_forward256', 'native_pack')
      for kind in ('attention', 'probe')),
    *('test_large_sft_' + variant + '_attention.py'
      for variant in ('batched_fused', 'hybrid', 'fast', 'fast512', 'single', 'hybrid_fused512', 'hybrid_fused1024', 'joined', 'fp16', 'joined_pack', 'joined_pack1024', 'joined_pack256', 'fused_fp16_forward', 'fused_fp16_forward256', 'native_pack')),
})


def add_selectors(native_source):
    changed = native_source
    seams = ((ENUM_CONTROL, ENUM_AFTER), (CONTROL_MAP_END, CONTROL_MAP_END + NATIVE_PACK_MAP)) if ENUM_CONTROL in native_source else EXPECTED_SOURCE
    for before, after in seams:
        original.require(changed.count(before) == 1 and after not in changed,
                         'Exact archived native runner selector seam required')
        changed = changed.replace(before, after, 1)
    return changed


def add_controller_rss(native_source):
    original.require(native_source.count('def check_rank_lease(output, plan):') == 1
                     and native_source.count(RSS_BEFORE) == 1 and 'def process_rss(' not in native_source,
                     'Exact controller RSS-only seam required')
    return native_source.replace('def check_rank_lease(output, plan):',
        RSS_HELPER + 'def check_rank_lease(output, plan):', 1).replace(RSS_BEFORE, RSS_AFTER, 1)


def archived(run, path, digest):
    location = Path(run['job']) / 'sources' / digest
    original.require(original.sha(location) == digest, 'Archived Python bytes changed: ' + path)
    return location.read_bytes()


def source_compatibility(native, candidate):
    a = {p: d for p, d in native['source_sha256'].items() if p.endswith('.py')}
    b = {p: d for p, d in candidate['source_sha256'].items() if p.endswith('.py')}
    original.require(a.keys() <= b.keys(), 'Candidate missing native Python pins')
    extras = sorted(b.keys() - a.keys())
    expected_directory = Path(__file__).resolve().parent
    original.require(all(Path(p).parent == expected_directory and Path(p).name in EXTRA_NAMES for p in extras),
                     'Unexpected candidate-only Python source')
    own = str(Path(__file__).resolve())
    original.require(b.get(own) == original.sha(__file__), 'Variant reader must be pinned before candidate launch')
    runner_changes = []
    comparison_helper_changes = []
    for path, digest in a.items():
        native_bytes, candidate_bytes = archived(native, path, digest), archived(candidate, path, b[path])
        if native_bytes == candidate_bytes:
            continue
        if path == own and digest == CONTROL_READER_SHA:
            comparison_helper_changes.append(dict(path=path, native_sha256=digest, candidate_sha256=b[path],
                scope='Known archived offline comparison helper; original quality_pair gates remain unchanged'))
            continue
        original.require(Path(path) == expected_directory / 'large_sft_run.py',
                         'Unexpected common Python source change: ' + path)
        text = native_bytes.decode()
        allowed = []
        if ENUM_BEFORE in text or ENUM_CONTROL in text:
            allowed.append(add_selectors(text))
        if RSS_BEFORE in text and 'def process_rss(' not in text:
            allowed += [add_controller_rss(value) for value in (text, *allowed)]
        original.require(candidate_bytes in [value.encode() for value in allowed],
                         'Runner differs beyond exact enum/provider-map additions or controller RSS fix')
        runner_changes.append(dict(path=path, native_sha256=digest, candidate_sha256=b[path],
                                   changes='Only exact selector additions and/or controller RSS missing/zombie-process fix'))
    for path in extras:
        archived(candidate, path, b[path])
    return dict(verified=True, archived_bytes_verified=True, native_python_pin_count=len(a),
                candidate_only_python_pins={p: b[p] for p in extras}, runner_selector_changes=runner_changes,
                comparison_helper_changes=comparison_helper_changes)


def compare(native, candidate):
    audit = source_compatibility(native, candidate)
    source = inspect.getsource(original.compare)
    seams = (
        ('a["attention"] == "native" and b["attention"] == "fused"',
         'a["attention"] == "native" and b["attention"] in _variants'),
        ('python_pins(native) == python_pins(fused) and native["states"] == fused["states"]',
         '_source_audit["verified"] and native["states"] == fused["states"]'),
    )
    for before, after in seams:
        original.require(source.count(before) == 1, 'Exact original pair-reader seam')
        source = source.replace(before, after, 1)
    scope = {**original.__dict__, '_variants': VARIANTS, '_source_audit': audit}
    exec(compile(source, str(__file__) + ':unchanged_quality_gates', 'exec'), scope)
    report = scope['compare'](native, candidate)
    report.update(schema='large_sft_quality_variant_pair_v1', candidate_attention=candidate['plan']['attention'],
                  candidate_job=candidate['job'], audited_source_compatibility=audit,
                  variant_reader_sha256=original.sha(__file__))
    if native.get('control_recovery'):
        report['control_recovery'] = native['control_recovery']
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--attention', choices=VARIANTS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        from large_sft_control_recovery import LABEL, load_native
        control = load_native(args.native) if args.native.name == LABEL else original.load_job(args.native, 'native')
        report = compare(control, original.load_job(args.candidate, args.attention))
    except (ValueError, KeyError, OSError, TypeError) as error:
        report = dict(schema='large_sft_quality_variant_pair_v1', candidate_attention=args.attention,
                      matched_identity_verified=False, short_endpoint_passed=False,
                      training_quality_qualified=False, error=str(error))
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({key: report[key] for key in ('matched_identity_verified', 'short_endpoint_passed')}))
    raise SystemExit(0 if report['short_endpoint_passed'] else 1)


if __name__ == '__main__':
    main()
