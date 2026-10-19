"""Relate first native output differences to captured one-hot proposal paths."""
import json
from pathlib import Path

HERE = Path(__file__).parent
state = json.loads((HERE / 'preliminary_GPU_state_v464.json').read_text())['engines']
outputs = {}
for label,version in (('A',461),('B',462)):
    spec = json.loads((HERE / f'{label}_spec_v{version}.json').read_text())
    outputs[label] = json.loads((Path(spec['work']) / 'results/phases.json').read_text())[2]['responses']


def used_point(label, case, position):
    final = outputs[label][case]['output_token_ids']
    for record in state[label]['records']:
        emitted = next((r for r in record['emitted'] if r['case_index']==case and
                        r['offset'] <= position < r['offset']+len(r['sampled'])),None)
        if emitted is None: continue
        for point in record['points']:
            if (point['case_index']==case and point['prediction_index']==position and
                    point['represented_generated_prefix']==final[:position]):
                next_point = next((p for p in record['points'] if p['case_index']==case and
                    p['row']==point['row']+1 and p['absolute_position']==point['absolute_position']+1),None)
                return dict(frame=point['frame'], row=point['row'], absolute_position=point['absolute_position'],
                    prefix_sha256=point['prefix_sha256'], next_proposal=(next_point['represented_generated_prefix'][-1]
                        if next_point is not None else None),
                    role='accepted_draft' if position < emitted['offset']+len(emitted['sampled'])-1 else 'resampled_last',
                    actual_output=final[position])
    return None


cases = []
for case,(left,right) in enumerate(zip(outputs['A'],outputs['B'],strict=True)):
    different = [i for i,(a,b) in enumerate(zip(left['output_token_ids'],right['output_token_ids'],strict=True)) if a!=b]
    position = different[0] if different else None
    a,b = (used_point(label,case,position) if position is not None else None for label in ('A','B'))
    comparable = a is not None and b is not None and a['prefix_sha256']==b['prefix_sha256']
    cases.append(dict(case_index=case,first_difference=position,A=a,B=b,first_difference_captured=comparable,
        same_next_proposal=(a['next_proposal']==b['next_proposal'] if comparable else None)))
report = dict(preliminary=True, matching_outputs=sum(r['first_difference'] is None for r in cases),
    first_differences_captured=sum(r['first_difference_captured'] for r in cases),
    captured_differences_with_same_next_proposal=sum(r['same_next_proposal'] is True for r in cases),
    cases=cases, scope='Lightweight metadata/client-output inspection only. Same represented prefix '
    'does not imply the same proposal/bonus role or target logits. A changed one-hot proposal '
    'can change seeded rejection trajectories without proving a change in target distribution. '
    'Full official-reader/hash/logit audit remains required; no quality/performance promotion.')
(HERE / 'preliminary_proposal_paths_v465.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ('matching_outputs','first_differences_captured',
    'captured_differences_with_same_next_proposal')}))
