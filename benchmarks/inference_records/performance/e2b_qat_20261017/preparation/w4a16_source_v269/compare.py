"""Reuse prior eligibility and projection results after verifying adapter bytes."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREP = HERE.parent

if __name__ == '__main__':
    original = PREP/'linear_backend_feasibility_v18_v3.json'
    old = json.loads(original.read_text())
    copied = json.loads((HERE/'receipt.json').read_text())
    rows = []
    for item in copied['files']:
        relative = item['source'].split('/vllm/',1)[1]
        prior = old['sources'][relative].encode()
        assert hashlib.sha256(prior).hexdigest() == item['sha256']
        assert Path(item['path']).read_bytes() == prior
        rows.append(dict(path=relative,sha256=item['sha256'],equal_to_V18=True))
    projection = PREP/'projection_operation_v39/readout.json'
    cases = json.loads(projection.read_text())['cases']
    ratios = [row['native_over_candidate']['triton'] for row in cases]
    result = dict(passed=True,adapter_files=rows,
        original_schema=old['quantization'],
        original_humming_eligibility=dict(cases=sum(r['provider']=='HummingLinearKernel' for r in old['rows']),
            all_eligible=all(r['eligible'] for r in old['rows'] if r['provider']=='HummingLinearKernel')),
        prior_Triton_native_over_candidate_range=[min(ratios),max(ratios)],
        evidence_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__),HERE/'receipt.json',original,projection)},
        decision='Reuse V18 adapter eligibility and V39 projection results: identical installed '
            'adapter bytes do not justify repeating Triton or a blanket BF16-cache trial. '
            'Humming remains an untested GPU operation candidate, conditional on the new loaded '
            'profile showing enough projection cost to justify a bounded numerical/timing screen.',
        scope='Static source equivalence and reuse of closed prior results only. No new '
            'model, GPU, arithmetic, performance, quality or serving-policy evidence.')
    with (HERE/'historical_reuse.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,identical_adapter_files=len(rows),
        prior_Triton_native_over_candidate_range=result['prior_Triton_native_over_candidate_range'])))
