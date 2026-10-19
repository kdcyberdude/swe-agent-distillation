"""Rebuild the evaluation-only external44 cohort from preserved validation data."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]


def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def key(source):return tuple(source[k] for k in ('dataset_id','revision','record_id'))


def disjoint(train,held):
    for fields in (('dataset_id','revision','record_id'),('instance_id',),('repo',)):
        def identities(rows):
            return {tuple(row[name].casefold().removesuffix('.git') for name in fields) for row in rows}
        assert not identities(train)&identities(held),('Training/heldout overlap',fields)


def select(rows):
    seen=set();selected=[]
    for number,line in enumerate(rows,1):
        row=json.loads(line);instance=row['source']['instance_id']
        if instance in seen or row['target_tokens']<32:continue
        seen.add(instance);selected.append((number,hashlib.sha256(line.encode()).hexdigest(),row))
    return selected


def build(output,training):
    sys.path.insert(0,str(ROOT/'benchmarks/sft_data'))
    from admission import load_protected,rejection_reason
    from transformers import AutoTokenizer
    try:
        from .prepare_varying import tokenize
        from .large_sft_quality import load_fixture
    except ImportError:
        from prepare_varying import tokenize
        from large_sft_quality import load_fixture
    data=ROOT/'data/sft_seed';source=data/'validation_windows.jsonl'
    report=json.loads((data/'validation_windows_report.json').read_text());split=json.loads((data/'report.json').read_text())
    assert sha(source)==report['output_sha256']
    assert sha(data/'validation.jsonl')==report['input_sha256']==split['validation_sha256']
    assert sha(data/'train.jsonl')==split['train_sha256']
    train=[json.loads(line)['source'] for line in (data/'train.jsonl').open()]
    held=[json.loads(line)['source'] for line in (data/'validation.jsonl').open()]
    disjoint(train,held);registry={key(s):s for s in held}
    protected=load_protected();assert len(protected['ids'])==129
    selected=select(source.open());assert len(selected)==44
    base=ROOT/'models/gemma-4-31b-it'
    assert sha(base/'tokenizer_config.json')==report['tokenizer_config_sha256']
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
    examples=[]
    for number,digest,row in selected:
        assert registry[key(row['source'])]==row['source'] and rejection_reason(row,protected) is None
        examples.append(dict(source=row['source'],**tokenize(tokenizer,row),source_line=number,
            source_line_sha256=digest,example_id=digest,family=row['axes']['family'],
            canonical_task_number=None,evaluation_only=True))
    assert len({e['source']['repo'] for e in examples})==23
    assert sum(len(e['input_ids']) for e in examples)==74311
    assert sum(e['target_tokens'] for e in examples)==2850 and max(len(e['input_ids']) for e in examples)==3102
    training=Path(training);current=json.loads(training.read_text())
    disjoint([e['source'] for e in current['examples']],[e['source'] for e in examples])
    masks=[{k:e[k] for k in ('input_ids','loss_start','target_tokens')} for e in examples]
    paths=[source,data/'validation_windows_report.json',data/'validation.jsonl',data/'train.jsonl',data/'report.json',
        ROOT/'benchmarks/task_ids.json',ROOT/'data/tasks.jsonl',ROOT/'benchmarks/sft_data/admission.py',
        Path(__file__),Path(__file__).with_name('prepare.py'),Path(__file__).with_name('prepare_varying.py'),training]
    tokenizer_pins={name:sha(base/name) for name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja')}
    result=dict(format='sft_quality_eval_v1',role='evaluation_only',examples=examples,global_input_tokens=74311,
        global_target_tokens=2850,unique_instances=44,source_dataset=str(source),source_sha256=sha(source),
        tokens_and_masks_sha256=hashlib.sha256(json.dumps(masks,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        tokenizer_path=str(base),tokenizer_references=tokenizer_pins,provenance={str(p):sha(p) for p in paths},
        training_fixture_sha256=sha(training),protected_count=129,source_instance_repository_overlap=0,
        selection='First existing window with >=32 targets for every validation instance, in source order; no quality outcomes or protected benchmark feedback.',
        scope='Fresh external44 evaluation-only cohort; original counts reproduced and exact admitted IDs/masks re-tokenized. No historical file-byte identity, model scores or quality qualification claim.')
    with Path(output).open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    checked,_=load_fixture(dict(quality_fixture=dict(path=str(output),sha256=sha(output)),inputs=str(training)))
    assert checked==result
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--training',type=Path,required=True)
    args=parser.parse_args();result=build(args.output,args.training)
    print(json.dumps(dict(output=str(args.output),sha256=sha(args.output),examples=44,repositories=23,input_tokens=74311,target_tokens=2850,
        tokens_and_masks_sha256=result['tokens_and_masks_sha256'],model_or_quality_executed=False)))
