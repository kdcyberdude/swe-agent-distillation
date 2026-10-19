"""Rebuild the original six natural training windows from admitted inputs."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
LENGTHS=[32140,32101,32212,32142,32078,32157]


def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def build(output):
    sys.path.insert(0,str(ROOT/'benchmarks/sft_data'))
    from admission import load_protected,rejection_reason
    from transformers import AutoTokenizer
    try:from .prepare_varying import tokenize,record_key
    except ImportError:from prepare_varying import tokenize,record_key
    data=ROOT/'data/sft_seed';source=data/'epoch_000_windows.jsonl'
    report=json.loads((data/'epoch_000_windows_report.json').read_text());split=json.loads((data/'report.json').read_text())
    assert sha(source)==report['output_sha256']
    for name in ('train','validation'):assert sha(data/(name+'.jsonl'))==split[name+'_sha256']
    train={record_key(row['source']):row['source'] for row in map(json.loads,(data/'train.jsonl').open())}
    held=[row['source'] for row in map(json.loads,(data/'validation.jsonl').open())]
    held_records={record_key(row) for row in held};held_instances={row['instance_id'] for row in held}
    protected=load_protected();assert len(protected['ids'])==129
    tokenizer_path=ROOT/'models/gemma-4-31b-it'
    assert sha(tokenizer_path/'tokenizer_config.json')==report['tokenizer_config_sha256']
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    examples=[];seen=set()
    for line_number,line in enumerate(source.open(),1):
        row=json.loads(line);s=row['source'];identity=s['instance_id']
        if identity in seen or not 32000<=row['token_count']<=32768 or row['target_tokens']<32:continue
        assert rejection_reason(row,protected) is None
        assert train[record_key(s)]==s and record_key(s) not in held_records and identity not in held_instances
        examples.append(dict(source=s,**tokenize(tokenizer,row),source_line=line_number,source_line_sha256=hashlib.sha256(line.encode()).hexdigest()))
        seen.add(identity)
        if len(examples)==6:break
    assert [len(row['input_ids']) for row in examples]==LENGTHS
    assert sum(row['target_tokens'] for row in examples)==2027
    result=dict(model='31b',context_cap=32768,examples=examples,global_input_tokens=192830,global_target_tokens=2027,
        source_dataset=str(source),source_sha256=sha(source),tokenizer_path=str(tokenizer_path),
        tokenizer_config_sha256=report['tokenizer_config_sha256'],scope=__doc__,protected_and_validation_excluded=True)
    with Path(output).open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=build(args.output)
    print(json.dumps(dict(output=str(args.output),lengths=LENGTHS,target_tokens=result['global_target_tokens'],sha256=sha(args.output))))
