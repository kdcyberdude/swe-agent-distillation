"""Find the first differing native PP output for each unchanged first sample."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from compare_first_sample_capture_CPU import compare as compare_head


def compare(run):
    head_report=compare_head(run);head_values={};values={};sources=[]
    responses={p:json.loads((run/'first_sample_probe'/(p+'.json')).read_text())['responses'] for p in ('serial_before','isolated6')}
    requests={(r['phase'],r['session']):r['payload']['prompt'] for r in map(json.loads,(run/'first_sample_probe/requests.jsonl').read_text().splitlines())}
    for record in map(json.loads,(run/'first_sample_capture/records.jsonl').read_text().splitlines()):
        tensor=load_file(run/'first_sample_capture'/record['file'])['hidden_states']
        for row in record['rows']:head_values[record['phase'],row['request_id']]=tensor[row['logit_row']]
    for rank in range(6):
        directory=run/'pipeline_capture'/f'rank{rank}'
        records=list(map(json.loads,(directory/'records.jsonl').read_text().splitlines()))
        for record in records:
            assert record['rank']==rank and record['phase'] in responses
            name=Path(record['file']);assert str(name)==name.name and name.suffix=='.safetensors'
            file=directory/name
            with file.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            assert digest==record['sha256'];sources.append(dict(rank=rank,file=str(name),sha256=digest))
            tensors=load_file(file);h=tensors['hidden_states'];position=tensors['positions']
            assert h.shape==(len(record['rows']),5376) and h.dtype==torch.bfloat16 and bool(torch.isfinite(h).all())
            assert position.shape==(len(record['rows']),) and not torch.is_floating_point(position)
            for selected,row in enumerate(record['rows']):
                phase=record['phase'];request=row['request_id'];i=row['request_index']
                assert record['request_ids'][i]==request
                assert row['query_row']==record['query_start_loc'][i]+row['prompt_tokens']-row['computed_prefill_tokens']-1
                matches=[r['session'] for r in responses[phase] if request.startswith(r['reply']['id']+'-0-')]
                assert len(matches)==1;session=matches[0];key=(phase,session,rank);assert key not in values
                prompt=requests[phase,session]
                assert len(prompt)==row['prompt_tokens'] and int(position[selected])==len(prompt)-1
                if rank==0:assert int(tensors['input_ids'][selected])==prompt[-1]
                if rank==5:assert torch.equal(h[selected],head_values[phase,request])
                values[key]=h[selected]
    assert values.keys()=={(p,i,r) for p in responses for i in range(6) for r in range(6)}
    rows=[]
    for i in range(6):
        per_stage=[]
        for rank in range(6):
            a,b=[values[p,i,rank] for p in responses];difference=a.double()-b.double()
            rms=float(difference.square().mean().sqrt());reference=float(a.double().square().mean().sqrt())
            per_stage.append(dict(rank=rank,BF16_words_different=int((a.view(torch.int16)!=b.view(torch.int16)).sum()),
                max_abs_difference=float(difference.abs().max()),RMS_difference=rms,serial_RMS=reference,relative_RMS=rms/reference if reference else None))
        first=next((r['rank'] for r in per_stage if r['BF16_words_different']),None)
        rows.append(dict(session=i,first_differing_pipeline_output_rank=first,stages=per_stage))
    return dict(completed=True,first_sample_pairs=6,all72stage_rows_mapped=True,
        all_last_prompt_positions_checked=True,all_rank0_prompt_token_ids_checked=True,
        all_last_stage_rows_equal_native_prehead_inputs=True,pairs=rows,head_comparison=head_report,
        tensor_sources=sources,scope='First affected PP output boundary in this same-engine capture. It does not identify an individual layer/kernel or prove a numerical error, quality loss, speed or MFU gain.')


if __name__=='__main__':print(json.dumps(compare(Path('/run'))))
