"""Freeze arithmetic geometry metadata from the exact genuine fresh93 K6 inputs."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
LAB=ROOT/'grpo_workstation_lab'
PREPARED=LAB/'experiments/K6MATCHEDCASTINPUTSCPU1/prepared/prepared_rollouts.json'
PROVENANCE=PREPARED.with_name('prepared_rollouts_provenance.json')
OUTPUT=LAB/'reports/k6_native_marlin_actual_segment_registry_v1.json'
PREPARED_SHA='e196eb779540c07eb7924cfdc2d3255bbe247525b4c462fb03adde549c32f9be'
PROVENANCE_SHA='6d680d707454764f1e2aa52fbbae1cb744f0099ae3bc2d69e8743137da8afe15'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def input_digest(ids):return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()


def build():
    if digest(PREPARED)!=PREPARED_SHA or digest(PROVENANCE)!=PROVENANCE_SHA:
        raise ValueError('Exact immutable fresh93 K6 inputs required')
    rollouts=json.loads(PREPARED.read_text());provenance=json.loads(PROVENANCE.read_text())
    if len(rollouts)!=6 or provenance['actor_arithmetic_candidate']!='QATSERVICEV93_emulate_precision_casts_true':
        raise ValueError('Six original actor93 rollouts required')
    rows=[];seen={}
    def add(ids,prompt,scope,rollout_index,segment_index):
        sha=input_digest(ids);signature=(prompt,len(ids),scope)
        if sha in seen and seen[sha]!=signature:
            raise ValueError('Same input fingerprint has conflicting geometry/scope')
        seen[sha]=signature
        rows.append({'input_ids_sha256':sha,'input_tokens':prompt,'sequence_tokens':len(ids),
            'scope':scope,'rollout_index':rollout_index,'segment_index':segment_index})
    for ri,rollout in enumerate(rollouts):
        if len(rollout['segments'])!=len(rollout['request_token_counts']):
            raise ValueError('Every genuine segment needs its original token counts')
        for si,(segment,counts) in enumerate(zip(rollout['segments'],rollout['request_token_counts'])):
            ids=segment['input_ids'];mask=segment['action_mask'];prompt=counts['input_tokens']
            if (not all(type(token) is int for token in ids) or len(ids)!=len(mask)
                    or mask!=[False]*prompt+[True]*counts['output_tokens']
                    or len(ids)!=prompt+counts['output_tokens'] or not 0<prompt<len(ids)<=32768):
                raise ValueError('Original contiguous prompt/action geometry differs')
            add(ids,prompt,'genuine_full',ri,si)
            add(ids[:-1],prompt,'genuine_trim_last',ri,si)
    if len(rows)!=260:
        raise ValueError('Exact130 genuine segments and their causal trim-last inputs required')
    add(rollouts[0]['segments'][0]['input_ids'][:2],1,'known_tail_padding',0,0)
    sources=[PREPARED,PROVENANCE,Path(__file__),LAB/'adapters/qat_recomputed_serial_update_v11.py',
        LAB/'reports/k6_matched_cast_serial_inputs_CPU_candidate_v1.json']
    return {'kind':'k6_native_marlin_actual_segment_registry_v1',
        'prepared_sha256':PREPARED_SHA,'provenance_sha256':PROVENANCE_SHA,
        'scope':'Geometry-only exactfresh93 genuineinputs; full130 +causaltrimlast130 +known2tokenzero-advantagepadding. No scores changed, unknown-input fallback or syntheticcapacity admission.',
        'source_sha256':{str(path.relative_to(ROOT)):digest(path) for path in sources},'rows':rows}


if __name__=='__main__':
    payload=build()
    with OUTPUT.open('x') as stream:stream.write(json.dumps(payload,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'path':str(OUTPUT),'sha256':digest(OUTPUT),'rows':len(payload['rows']),
        'unique_input_fingerprints':len({row['input_ids_sha256'] for row in payload['rows']})}))
