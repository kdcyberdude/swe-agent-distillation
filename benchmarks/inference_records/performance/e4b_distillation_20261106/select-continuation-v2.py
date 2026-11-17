from pathlib import Path
import hashlib,json
from transformers import AutoTokenizer
state=Path('/alex/gemma_swe_artifacts/e4b_distillation_20261106')
tok=AutoTokenizer.from_pretrained('/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct',local_files_only=True)
marker=tok('<|channel>thought\n',add_special_tokens=False)['input_ids']
out=state/'continuation-v2-inputs';out.mkdir(exist_ok=False)
report={'scope':'Natural complete-prefix native-v2 tool continuations near4K; diagnostic only, no32K or task-accuracy claim.','splits':{}}
for split,count in [('train',4),('validation',2)]:
 rows=[json.loads(s) for s in (state/'windows-v2'/f'{split}.jsonl').open()]
 candidates=[r for r in rows if r['token_count']<=4096 and r['target_tokens']<=256 and r['input_ids'][r['loss_start']-len(marker):r['loss_start']]==marker]
 candidates.sort(key=lambda r:abs(4090-r['token_count']))
 selected=[];seen=set()
 for r in candidates:
  if r['source']['instance_id'] not in seen:
   selected.append(r);seen.add(r['source']['instance_id'])
  if len(selected)==count:break
 assert len(selected)==count
 destination=out/f'{split}.jsonl'
 destination.write_text(''.join(json.dumps(r)+'\n' for r in selected))
 report['splits'][split]={'rows':len(selected),'lengths':[r['token_count'] for r in selected],'target_tokens':[r['target_tokens'] for r in selected],'sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),'all_prefixes_end_thought_open':True}
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
controller=(state/'launch-smoke-v2.py').read_text()
controller=controller.replace("if pinned.exists():raise RuntimeError('Preserve the pinned worker')\nshutil.copy2(root/'benchmarks/training_perf/e4b_distill.py',pinned)","assert pinned.is_file()")
controller=controller.replace('e4b-distill-smoke-20261106-b','e4b-distill-continuation-20261106-a').replace("state/'windows-v2/train.jsonl'","state/'continuation-v2-inputs/train.jsonl'").replace("state/'windows-v2/validation.jsonl'","state/'continuation-v2-inputs/validation.jsonl'").replace("'smoke-v2'","'continuation-smoke-v2'").replace('smoke-v2-controller','continuation-smoke-v2-controller').replace("'2048'","'4096'").replace('<=2048-token, native-prefix-v2 external windows','<=4096-token, native-prefix-v2 tool continuations').replace('Recheck gradients/export after confirmed serialization correction','Exercise actual thought-channel closure targets in real training')
(state/'launch-continuation-v2.py').write_text(controller)
print(json.dumps(report))
