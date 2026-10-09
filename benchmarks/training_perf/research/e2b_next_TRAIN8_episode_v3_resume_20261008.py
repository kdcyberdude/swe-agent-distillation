"""Same v2 classification episode with a source-bound pre-tool image-alias receipt."""
import json
from pathlib import Path
import types

import e2b_next_TRAIN8_episode_v2_resume_20261008 as original
from e2b_next_TRAIN8_episode_v2_resume_20261008 import SOURCE, SOURCE_SHA, UPSTREAM, UPSTREAM_SHA, BASE, HEAD, TREE, SNAPSHOT_SHA, verify_snapshot_reset, require, sha


def module_source():
    source = original.module_source()
    seams = [
        ('    run_dir.mkdir(parents=True, exist_ok=False)\n', "    run_dir.mkdir(parents=True, exist_ok=False)\n    (run_dir/'Docker-image-alias-gate.json').write_text(json.dumps(runner._TRAIN8_IMAGE_ALIAS_EVIDENCE, indent=2)+'\\n')\n"),
        ("        Path(__import__('e2b_next_TRAIN8_syntax_grade_resume_20261008').__file__),", "        Path(__import__('e2b_next_TRAIN8_syntax_grade_resume_20261008').__file__),\n        Path(__import__('e2b_next_TRAIN8_image_alias_resume_20261008').__file__), run_dir/'Docker-image-alias-gate.json',"),
    ]
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1, 'Unique image receipt episode seam changed')
        changed = changed.replace(before, after)
    recovered = changed
    for before, after in reversed(seams):
        require(recovered.count(after) == 1, 'Ambiguous image receipt episode inverse')
        recovered = recovered.replace(after, before)
    require(recovered == source, 'Whole v2 syntax/q/tool/grader episode inverse differs')
    return changed


def prepared():
    scope = {'__name__': '_TRAIN8_image_alias_episode', '__file__': str(Path(__file__).resolve()),
        'verify_snapshot_reset': verify_snapshot_reset, 'ORIGINAL_EPISODE': SOURCE, 'UPSTREAM_EVIDENCE': UPSTREAM}
    exec(compile(module_source(), str(SOURCE)+':original-image-alias-receipt', 'exec'), scope)
    return types.SimpleNamespace(**scope)


def collect_attempt(**kwargs):
    return prepared().collect_attempt(**kwargs)
