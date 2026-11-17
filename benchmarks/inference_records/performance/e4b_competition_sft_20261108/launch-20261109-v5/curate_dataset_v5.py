"""Exclude whole episodes with explicit contradictory summary completion claims.

Original replay evidence stays intact. Accepted token files are exact copies, verified again before training.
"""
import gzip,hashlib,json,re,shutil,sys
from collections import Counter
from pathlib import Path
source,destination=map(Path,sys.argv[1:])
clear_pending=re.compile(r'\bno(?:\s+(?:immediate|further|other|known))?\s+(?:unresolved|pending|remaining)\s+(?:tasks?|work|issues?|questions?|blockers?)\b',re.I)
destination.mkdir(exist_ok=False)
directories=[source] if (source/'train').exists() else sorted(source.glob('shard-*'))
report=dict(source=str(source),status='complete',policy='Reject whole completed episodes whose summary body explicitly clears pending work before terminal submission. This is a conservative contradiction filter, not factuality certification.',counts={},rejected=[])
for directory in directories:
 out=destination if directory==source else destination/directory.name;out.mkdir(exist_ok=True)
 shutil.copyfile(directory/'manifest.json',out/'manifest.json')
 shutil.copyfile(directory/'provider_calls.jsonl',out/'provider_calls.jsonl')
 counts=Counter()
 for split in ('train','validation'):
  (out/split).mkdir()
  for receipt in sorted((directory/split).glob('*.json')):
   result=json.loads(receipt.read_text());reason=None
   if result['status']=='complete':
    with gzip.open(receipt.with_suffix('.jsonl.gz'),'rt') as stream:
     for line in stream:
      row=json.loads(line)
      if row['kind']!='summary':continue
      body=row['target']['content'].rsplit('Pending action:',1)[0]
      match=clear_pending.search(body)
      if match:
       reason='Contradictory pre-submission summary clears pending work: '+match[0]
       report['rejected'].append(dict(episode_sha256=result['episode_sha256'],split=split,summary_number=row['summary_number'],reason=reason,original_receipt=str(receipt),original_receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest()))
       break
   if reason:result.update(status='quarantined',error=reason,original_status='complete')
   (out/split/receipt.name).write_text(json.dumps(result,indent=2)+'\n')
   counts[split+':'+result['status']]+=1
   if result['status']=='complete':
    token_file=receipt.with_suffix('.jsonl.gz');shutil.copyfile(token_file,out/split/token_file.name)
 report['counts'][str(out.relative_to(destination))]=counts
(destination/'curation-report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status='complete',counts=report['counts'],rejected=len(report['rejected']))),flush=True)
