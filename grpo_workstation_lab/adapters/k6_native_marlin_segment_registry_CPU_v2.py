"""Add the known causal trim-last of the zero-advantage two-token padding."""
import json
from pathlib import Path
import k6_native_marlin_segment_registry_CPU_v1 as previous

OUTPUT=previous.LAB/'reports/k6_native_marlin_actual_segment_registry_v2.json'


if __name__=='__main__':
    payload=previous.build()
    payload['kind']='k6_native_marlin_actual_segment_registry_v2'
    payload['rows'].append({'input_ids_sha256':previous.input_digest([2]),'input_tokens':1,
        'sequence_tokens':1,'scope':'known_tail_padding','rollout_index':0,'segment_index':0})
    payload['source_sha256'][str(Path(__file__).resolve().relative_to(previous.ROOT))]=previous.digest(__file__)
    payload['source_sha256'][str(previous.OUTPUT.relative_to(previous.ROOT))]=previous.digest(previous.OUTPUT)
    payload['scope']='Geometry-only exactfresh93 genuineinputs; full130 +causaltrimlast130 +known2tokenzero-advantagepadding/full+trimlast. No scores changed, unknown-input fallback or syntheticcapacity admission.'
    with OUTPUT.open('x') as stream:stream.write(json.dumps(payload,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'path':str(OUTPUT),'sha256':previous.digest(OUTPUT),'rows':len(payload['rows']),
        'unique_input_fingerprints':len({row['input_ids_sha256'] for row in payload['rows']})}))
