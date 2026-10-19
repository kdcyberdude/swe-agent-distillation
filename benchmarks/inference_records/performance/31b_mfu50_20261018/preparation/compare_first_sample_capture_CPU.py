"""Compare real first-sample BF16 hidden rows and untouched native logits."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def compare(run):
    phases=('serial_before','isolated6'); values={}; sources=[]
    replies={phase:json.loads((run/'first_sample_probe'/(phase+'.json')).read_text())['responses'] for phase in phases}
    records=[json.loads(l) for l in (run/'first_sample_capture/records.jsonl').read_text().splitlines()]
    assert 2 <= len(records) <= 12
    for record in records:
        phase=record['phase']; assert phase in phases
        name=Path(record['file']); assert name.name==str(name) and name.suffix=='.safetensors'
        file=run/'first_sample_capture'/name
        with file.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
        assert digest==record['sha256']; sources.append(dict(file=str(name),sha256=digest))
        tensors=load_file(file); assert set(tensors)=={'hidden_states','selected_logits'}
        h,l=tensors['hidden_states'],tensors['selected_logits']
        assert h.dtype==torch.bfloat16 and list(h.shape)==record['head_input_shape'] and h.shape[1]==5376
        assert l.dtype in (torch.bfloat16,torch.float32) and l.shape==(len(record['rows']),262144)
        assert bool(torch.isfinite(h).all()) and bool(torch.isfinite(l).all())
        for selected,row in enumerate(record['rows']):
            request=row['request_id']; i=row['request_index']; position=row['logit_row']
            assert record['request_ids'][i]==request and record['cu_num_logits'][i]==position
            assert record['cu_num_logits'][i+1]-position==1
            assert 0<=row['computed_prefill_tokens']<row['prompt_tokens']<=32768
            assert row['computed_prefill_tokens']+row['scheduled_queries']>=row['prompt_tokens']
            sessions=[r['session'] for r in replies[phase] if request.startswith(r['reply']['id']+'-0-')]
            assert len(sessions)==1 and (phase,sessions[0]) not in values
            values[phase,sessions[0]]=dict(hidden=h[position],logits=l[selected],head_rows=h.shape[0],request=request)
    assert values.keys()=={(p,i) for p in phases for i in range(6)}
    pairs=[]
    for i in range(6):
        a,b=[values[p,i] for p in phases]
        hdiff=a['hidden'].double()-b['hidden'].double(); ldiff=a['logits'].double()-b['logits'].double()
        hidden_diff=int((a['hidden'].view(torch.int16)!=b['hidden'].view(torch.int16)).sum())
        logit_diff=int((ldiff!=0).sum())
        left,right=[replies[p][i]['reply']['choices'][0]['logprobs']['top_logprobs'][0] for p in phases]
        common=left.keys()&right.keys(); lp=max((abs(left[k]-right[k]) for k in common),default=None)
        classification='before_target_logits' if hidden_diff else 'inside_target_logits_path' if logit_diff else 'after_target_logits' if left!=right else 'first_sample_identical'
        pairs.append(dict(session=i,serial_head_rows=a['head_rows'],mixed_head_rows=b['head_rows'],
            hidden_BF16_words_different=hidden_diff,hidden_max_abs_difference=float(hdiff.abs().max()),
            hidden_RMS_difference=float(hdiff.square().mean().sqrt()),logit_values_different=logit_diff,
            logits_dtype=str(a['logits'].dtype),logit_max_abs_difference=float(ldiff.abs().max()),
            logit_RMS_difference=float(ldiff.square().mean().sqrt()),API_first_top5_sets_equal=left.keys()==right.keys(),
            API_first_top5_max_common_logprob_difference=lp,first_sample_difference_stage=classification))
    return dict(completed=True,actual_first_sample_pairs=6,pairs=pairs,tensor_sources=sources,
        scope='Same-engine original first generated sample only. Exact hidden/logit differences localize this sample to before/inside/after the target logits path, not a precise kernel, FP64 accuracy, full reply equivalence, model quality or performance.')


if __name__=='__main__':print(json.dumps(compare(Path('/run'))))
