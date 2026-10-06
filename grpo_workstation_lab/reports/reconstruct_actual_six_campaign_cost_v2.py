"""Narrow successor: final CURRENT serving belongs to evaluation, not a diagnostic."""
import ast
import hashlib
from pathlib import Path

PREDECESSOR = Path(__file__).with_name('reconstruct_actual_six_campaign_cost_v1.py')
PREDECESSOR_SHA = 'dff905519c5b73630d113f640987b82c98551c98b8261fbef93d1124ccfaaf34'
text = PREDECESSOR.read_text()
assert hashlib.sha256(text.encode()).hexdigest() == PREDECESSOR_SHA
changes = {
    "if 'CURRENT' in name: return 'separate_controlled_CURRENT_diagnostic'":
        "if name.startswith('RESUMNATIVEK6') and 'CURRENT' in name: return 'separate_controlled_CURRENT_diagnostic'",
    "original = [row for row in rows if 'CURRENT' not in row['id']]":
        "original = [row for row in rows if not (row['id'].startswith('RESUMNATIVEK6') and 'CURRENT' in row['id'])]",
    "diagnostic = [row for row in rows if 'CURRENT' in row['id']]":
        "diagnostic = [row for row in rows if row['id'].startswith('RESUMNATIVEK6') and 'CURRENT' in row['id']]\n    assert len(original) == 48 and len(diagnostic) == 5",
    "actual_six_campaign_cost_reconstruction_v1.json": "actual_six_campaign_cost_reconstruction_v2.json",
    "'kind': 'actual_six_campaign_cost_reconstruction_v1'":
        "'kind': 'actual_six_campaign_cost_reconstruction_v2', 'supersedes_invalid_classification_V1': 'V1 broad CURRENT substring wrongly excluded final CURRENT serving GPU0; V1 sources/output preserved'",
}
for old, new in changes.items():
    assert text.count(old) == 1, old
    text = text.replace(old, new, 1)
tree = ast.parse(text, filename=str(PREDECESSOR))
assert isinstance(tree.body[-1], ast.If)
tree.body.pop()  # Install inherited functions before this successor's sole main guard.
exec(compile(tree, str(PREDECESSOR), 'exec'), globals())
PINS[str(PREDECESSOR)] = PREDECESSOR_SHA
old_report = Path(__file__).with_name('actual_six_campaign_cost_reconstruction_v1.json')
PINS[str(old_report)] = hashlib.sha256(old_report.read_bytes()).hexdigest()
assert phase('RESUMHEADPP1FINALCURRENT1') == 'final_evaluation_serving_setup_warm_capture_gaps'
assert phase('RESUMNATIVEK6UPDATECURRENTFAST2') == 'separate_controlled_CURRENT_diagnostic'
assert merged_seconds([('2026-10-04T00:00:00+00:00', '2026-10-04T00:00:02+00:00'),
    ('2026-10-04T00:00:01+00:00', '2026-10-04T00:00:03+00:00')]) == 3

if __name__ == '__main__':
    main()
