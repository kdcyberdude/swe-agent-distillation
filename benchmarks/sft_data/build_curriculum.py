"""Select external traces by broad task family, preserving repository holdouts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from admission import normalized_repo, write_jsonl

# Aggregate planning taxonomy only; no protected per-task labels enter examples.
# Nine target families receive90% of the mixture; general repair retains10%.
FAMILY_WEIGHTS = dict(dependency_compatibility=333,routing_lifecycle=162,api_contract=72,
    docs_release=36,rendering_widgets=225,console_interaction=99,diagnostics_syntax=108,
    http_semantics=90,transport_connections=36,general_repair=129)


def select_mixture(rows, count, weights):
    buckets = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in sorted(rows,key=lambda r:hashlib.sha256(('42\0'+r['source']['record_id']).encode()).hexdigest(),reverse=True):
        identity = normalized_repo(row['source']['repo']),row['source']['instance_id']
        if identity in seen:
            continue
        seen.add(identity)
        family = row['axes']['family']
        if family not in weights:
            raise ValueError('unknown task family: '+family)
        buckets[family][row['source']['teacher']].append(row)
    available = {family:sum(map(len,teachers.values())) for family,teachers in buckets.items()}
    selected, families, teachers = [],Counter(),Counter()
    while len(selected)<count:
        active = [family for family,groups in buckets.items() if any(groups.values())]
        if not active:
            break
        family = max(sorted(active),key=lambda f:weights[f]/(families[f]+1))
        teacher = min((t for t,items in buckets[family].items() if items),
                      key=lambda t:(teachers[(family,t)],t))
        selected.append(buckets[family][teacher].pop())
        families[family] += 1
        teachers[(family,teacher)] += 1
    total = sum(weights.values())
    desired = {family:count*weight//total for family,weight in weights.items()}
    remainders = sorted(weights,key=lambda f:(-(count*weights[f]%total),f))
    for family in remainders[:count-sum(desired.values())]:
        desired[family] += 1
    return selected,dict(requested=count,selected=len(selected),available=available,desired=desired,
        actual=dict(families),shortfalls={f:n-families[f] for f,n in desired.items() if families[f]<n})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--train-tasks',type=int,default=2400)
    parser.add_argument('--validation-tasks',type=int,default=300)
    args = parser.parse_args()
    if min(args.train_tasks,args.validation_tasks)<=0:
        parser.error('require positive cohort sizes')
    report = dict(policy='Task-family planning weights; publisher success is not local replay verification.',
        training_family_weights=FAMILY_WEIGHTS,splits={},source_sha256={})
    cohorts = {}
    for split in ('train','validation'):
        source = args.candidates/(split+'.jsonl')
        with source.open('rb') as stream:
            report['source_sha256'][split] = hashlib.file_digest(stream,'sha256').hexdigest()
        rows = [json.loads(line) for line in source.open()]
        count = args.train_tasks if split=='train' else args.validation_tasks
        weights = FAMILY_WEIGHTS if split=='train' else {f:1 for f in FAMILY_WEIGHTS}
        cohorts[split],report['splits'][split] = select_mixture(rows,count,weights)
        if not cohorts[split]:
            raise ValueError('empty '+split+' cohort')
    repos = [{normalized_repo(r['source']['repo']) for r in rows} for rows in cohorts.values()]
    if repos[0]&repos[1]:
        raise ValueError('candidate repository holdout overlap')
    args.output.mkdir(parents=True,exist_ok=False)
    for split,rows in cohorts.items():
        write_jsonl(args.output/(split+'.jsonl'),rows)
        report['splits'][split]['repositories'] = len({normalized_repo(r['source']['repo']) for r in rows})
    report['selector_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
