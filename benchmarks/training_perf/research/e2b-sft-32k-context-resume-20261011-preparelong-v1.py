"""Freeze six existing long single-document SFT examples; CPU-only, no padding."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
resource.setrlimit(resource.RLIMIT_AS, (4 * 2**30, 4 * 2**30))
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'benchmarks/sft_data'))
from admission import load_protected, rejection_reason

PREFIX = ROOT / 'benchmarks/training_perf/research/e2b-sft-32k-context-resume-20261011-'

def output(suffix):
    return Path(str(PREFIX) + suffix)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(2**20), b''):
            h.update(data)
    return h.hexdigest()

def key(s):
    return tuple(s[k] for k in ('dataset_id', 'revision', 'record_id'))

def main():
    started = time.monotonic()
    seed = ROOT / 'data/sft_seed'
    report = json.loads((seed / 'report.json').read_text())
    wr = json.loads((seed / 'epoch_000_windows_report.json').read_text())
    protected = load_protected()
    assert len(protected['ids']) == 129
    registry = {(s['dataset_id'],s['revision'],s['file']) for s in report['sources']}
    read_bytes = 0
    def stream_sources(name, expected):
        nonlocal read_bytes
        h, records = hashlib.sha256(), {}
        with (seed / name).open('rb') as f:
            for line in f:
                h.update(line); read_bytes += len(line)
                if line.strip():
                    source = json.loads(line)['source']
                    records[key(source)] = source
        assert h.hexdigest() == expected, name
        return records
    train = stream_sources('train.jsonl', report['train_sha256'])
    held = stream_sources('validation.jsonl', report['validation_sha256'])
    held_instances = {s['instance_id'] for s in held.values()}
    held_repos = {s['repo'] for s in held.values()}
    best = {}
    h = hashlib.sha256()
    with (seed / 'epoch_000_windows.jsonl').open('rb') as f:
        for number, line in enumerate(f, 1):
            h.update(line); read_bytes += len(line)
            assert read_bytes <= 256 * 2**20
            row = json.loads(line)
            s = row['source']
            if not 28672 <= row['token_count'] <= 32768 or row['target_tokens'] < 32:
                continue
            old = best.get(s['instance_id'])
            if old and (old[2]['token_count'] >= 32000 or row['token_count'] < 32000):
                continue
            assert rejection_reason(row, protected) is None
            assert train.get(key(s)) == s
            assert key(s) not in held and s['instance_id'] not in held_instances and s['repo'] not in held_repos
            assert (s['dataset_id'],s['revision'],s['source_file']) in registry
            best[s['instance_id']] = (number, hashlib.sha256(line).hexdigest(), row)
    assert h.hexdigest() == wr['output_sha256']
    rows = sorted(best.values(), key=lambda item: (item[2]['token_count'] < 32000, item[0]))[:6]
    assert len(rows) == 6
    from transformers import AutoTokenizer
    outputs, tokenizer_refs, encoded_models = [], {}, {}
    for label, model in [('e2b','gemma-4-E2B-it'), ('31b','gemma-4-31b-it')]:
        base = ROOT / 'models' / model
        refs = {name: sha(base / name) for name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja')}
        assert refs['tokenizer_config.json'] == wr['tokenizer_config_sha256']
        tokenizer_refs[label] = {'path':str(base),'sha256':refs}
        tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        examples = []
        for number, line_hash, row in rows:
            messages = row['messages']
            assert messages[-1]['role'] == 'assistant'
            text = tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=False)
            sentinel = 'SFT_TARGET_START_' + row['source']['record_id'].replace('-','')
            dummy = tokenizer.apply_chat_template(messages[:-1]+[{'role':'assistant','content':sentinel}],tokenize=False,add_generation_prompt=False)
            assert dummy.count(sentinel) == 1
            prefix = dummy[:dummy.index(sentinel)]
            ids = tokenizer(text,add_special_tokens=False)['input_ids']
            preceding = tokenizer(prefix,add_special_tokens=False)['input_ids']
            assert text.startswith(prefix) and ids[:len(preceding)] == preceding
            assert 0 < len(preceding) < len(ids)
            assert (len(ids),len(preceding),len(ids)-len(preceding)) == (row['token_count'],row['loss_start'],row['target_tokens'])
            examples.append({'source':row['source'],'input_ids':ids,'loss_start':len(preceding),'target_tokens':len(ids)-len(preceding),
                'source_line':number,'source_line_sha256':line_hash,'canonical_task_number':None})
        encoded_models[label] = examples
        del tokenizer
    assert encoded_models['e2b'] == encoded_models['31b']
    provenance = {str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),seed/'report.json',seed/'epoch_000_windows_report.json',ROOT/'benchmarks/sft_data/admission.py',ROOT/'benchmarks/training_perf/prepare.py',ROOT/'benchmarks/task_ids.json',ROOT/'data/tasks.jsonl')}
    for label in ('e2b','31b'):
        examples = encoded_models[label]
        doc = {'context':'32k','context_cap':32768,'cohort':'natural_long_single_document_v1','source_dataset':str(seed/'epoch_000_windows.jsonl'),
            'source_sha256':wr['output_sha256'],'tokenizer_references':tokenizer_refs,'model':label,'examples':examples,
            'global_input_tokens':sum(len(e['input_ids']) for e in examples),'global_target_tokens':sum(e['target_tokens'] for e in examples),
            'objective':'sum supervised-token NLL divided by this global batch supervised-token count; existing sft.py normalization',
            'scope':'New long single-document diagnostic, separate from8K; no padding or new truncation; native local/global attention; not exact32768stress',
            'provenance':provenance}
        path = output(f'long-{label}-v1.json')
        with path.open('x') as f: f.write(json.dumps(doc,indent=2)+'\n')
        outputs.append({'path':str(path),'sha256':sha(path)})
    proof = {'passed':True,'runtime_qualified':False,'outputs':outputs,'source_dataset_bytes_read':read_bytes,
        'eligible_distinct_tasks':len(best),'selected_lengths':[r['token_count'] for _,_,r in rows],
        'target_lengths':[r['target_tokens'] for _,_,r in rows],'source_lines':[n for n,_,_ in rows],
        'exact_both_model_token_ids_and_target_masks':True,'protected_overlap':0,'validation_instance_or_repo_overlap':0,
        'elapsed_seconds':time.monotonic()-started,'tokenizer_references':tokenizer_refs,'provenance':provenance}
    with output('long-proof-v1.json').open('x') as f: f.write(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))

if __name__ == '__main__': main()
