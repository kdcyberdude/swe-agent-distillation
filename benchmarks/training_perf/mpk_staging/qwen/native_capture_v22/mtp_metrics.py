"""Raw native reader dataclasses -> established four-position MTP work contract."""
import json
from mtp_work import work
NAMES=('vllm:spec_decode_num_drafts','vllm:spec_decode_num_draft_tokens','vllm:spec_decode_num_accepted_tokens','vllm:spec_decode_num_accepted_tokens_per_pos')
def scrape(rows):
    result={}
    for row in rows:
        name=row['name']
        if name not in NAMES:continue
        labels=row.get('labels',{})
        if not isinstance(labels,dict) or any(not isinstance(k,str) or not isinstance(v,str) for k,v in labels.items()):raise ValueError('Original metric labels required')
        values=enumerate(row['values']) if name==NAMES[3] else [(None,row['value'])]
        if name==NAMES[3] and len(row['values'])!=4:raise ValueError('Original four MTP positions required')
        for position,value in values:
            if isinstance(value,bool):raise ValueError('MTP counters cannot be booleans')
            current=dict(labels)
            if position is not None:current['position']=str(position)
            key=name+'_total{'+','.join(k+'='+json.dumps(v) for k,v in sorted(current.items()))+'}'
            if key in result:raise ValueError('Duplicate native metric labels')
            result[key]=value
    return result

def validate_snapshots(before,after):
    result=work(scrape(before),scrape(after))
    result['accepted_fraction']=result['accepted_tokens']/result['draft_tokens']
    return result
