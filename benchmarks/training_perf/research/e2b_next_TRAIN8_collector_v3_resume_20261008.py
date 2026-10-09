"""Held v3 collector: original image alias with separate exact-byte admission."""
from pathlib import Path
import types

import e2b_next_TRAIN8_collector_v2_resume_20261008 as original
import e2b_next_TRAIN8_image_alias_resume_20261008 as image
from e2b_next_TRAIN8_group_resume_20261008 import require, sha


def module_source():
    require(sha(original.__file__) == '23965ce92123845df0d408c60ba346f1ab892b0ea761752cffedfe28e145e8b5', 'Frozen v2 worker changed')
    source = original.module_source()[0]
    seams = [
        ('e2b_next_TRAIN8_episode_v2_resume_20261008.py', 'e2b_next_TRAIN8_episode_v3_resume_20261008.py'),
        ("plan['schema']=='e2b_next_TRAIN8_source_syntax_K6_preparation_v2'", "plan['schema']=='e2b_next_TRAIN8_original_image_alias_K6_preparation_v3'"),
        ('    summary_protocol_gate(plan, packet)\n', '    summary_protocol_gate(plan, packet)\n    image_admission()\n'),
    ]
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1, 'Unique v3 alias worker seam changed')
        changed = changed.replace(before, after)
    recovered = changed
    for before, after in reversed(seams):
        require(recovered.count(after) == 1, 'Ambiguous v3 alias source inverse')
        recovered = recovered.replace(after, before)
    require(recovered == source, 'Whole v2 q/limits/classification/cleanup worker inverse differs')
    return changed, seams


def summary_protocol_gate(plan, packet):
    original.summary_protocol_gate(plan, packet)
    require(plan.get('Docker_image_alias_contract') == packet.get('Docker_image_alias_contract') == image.CONTRACT,
        'Original image alias/digest admission must be explicit')
    require(all(packet['source_sha256'].get(str(path)) == sha(path) for path in
        (Path(__file__), Path(image.__file__))), 'Actual v3 alias sources are not pinned')


def prepared():
    scope = {'__name__': '_TRAIN8_original_image_alias_collector', '__file__': str(Path(__file__).resolve()),
        'summary_bind_runner': image.bind_runner, 'image_admission': image.image_gate,
        'summary_protocol_gate': summary_protocol_gate, 'SUMMARY_INPUT_PROTOCOL': original.original.projection.CONTRACT}
    exec(compile(module_source()[0], original.__file__+':original-image-alias', 'exec'), scope)
    return types.SimpleNamespace(**scope)


if __name__ == '__main__':
    prepared().main()
