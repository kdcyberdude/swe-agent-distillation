"""Read-only audit of the live run; no model loading or GPU work."""
import collections,datetime,hashlib,json,math,statistics
from pathlib import Path
from zoneinfo import ZoneInfo
state=Path('/alex/gemma_swe_artifacts/e4b_kernel_opt_20261107');prior=Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
output=state/'learning-audit-20261107-v1';output.mkdir(exist_ok=False)
source=prior/'full-train-v9/events.jsonl';raw=source.read_bytes();complete=raw if raw.endswith(b'\n') else raw[:raw.rfind(b'\n')+1]
(output/'events.snapshot.jsonl').write_bytes(complete)
full_bytes=(prior/'full-train-v9/manifest.json').read_bytes();(output/'manifest.snapshot.json').write_bytes(full_bytes);full=json.loads(full_bytes)
base_path=state/'qualification-v1/seed-3407/manifest.json';base_bytes=base_path.read_bytes();(output/'panel-baseline-manifest.snapshot.json').write_bytes(base_bytes);base=json.loads(base_bytes)
assert base['input_sha256']==full['input_sha256'] and base['source_sha256']==full['source_sha256'] and base['base_config_sha256']==full['base_config_sha256']
assert base['validation_tasks']==full['validation_tasks']
recipe_diff={k:[base['recipe'].get(k),full['recipe'].get(k)] for k in set(base['recipe'])|set(full['recipe']) if base['recipe'].get(k)!=full['recipe'].get(k)}
assert set(recipe_diff)=={'full_validation','validation_interval'}
initial=base['validation_initial'];assert initial['windows']==initial['tasks']==64
updates=[];validations=[dict(step=0,metrics=initial,source='Reused exact-source/data untrained panel baseline')];full_points=[]
for row in map(json.loads,complete.splitlines()):
 if row['event']=='optimizer_step':updates.append(dict(step=len(updates)+1,**row))
 elif row['event']=='validation_periodic':
  assert row['optimizer_step']==len(updates)
  assert row['windows']==initial['windows'] and row['tasks']==initial['tasks'] and row['target_tokens']==initial['target_tokens']
  for name,g in initial['groups'].items():
   assert all(row['groups'][name][key]==g[key] for key in ('windows','tasks','target_tokens'))
  validations.append(dict(step=len(updates),metrics=row,source='Current full job fixed64 panel'))
 elif row['event'] in ('validation_initial','validation_epoch'):
  full_points.append(dict(step=len(updates),metrics=row))
assert len(updates)>0 and len(validations)>1
assert all(math.isfinite(r[k]) for r in updates for k in ('loss','grad_norm','lr'))
assert all(r['grad_norm']>0 and r['lr']>0 for r in updates)
latest=validations[-1]['metrics'];first_periodic=validations[1]['metrics']
def quantile(values,q):return sorted(values)[max(0,math.ceil(q*len(values))-1)]
def weighted(rows):return sum(r['loss']*r['target_tokens'] for r in rows)/sum(r['target_tokens'] for r in rows)
bins=[]
for start in range(0,len(updates)-127,128):
 rows=updates[start:start+128];bins.append(dict(first_step=rows[0]['step'],step=rows[-1]['step'],nll=weighted(rows),targets=sum(r['target_tokens'] for r in rows),grad_p50=statistics.median(r['grad_norm'] for r in rows),grad_p95=quantile([r['grad_norm'] for r in rows],.95)))
slices=[]
for name,before in initial['groups'].items():
 after=latest['groups'][name]
 slices.append(dict(name=name,baseline=before['nll'],latest=after['nll'],reduction_percent=100*(1-after['nll']/before['nll']),tasks=after['tasks'],windows=after['windows'],targets=after['target_tokens'],since_step500=after['nll']-first_periodic['groups'][name]['nll']))
recent=updates[-512:];grads=[r['grad_norm'] for r in updates];recent_grads=[r['grad_norm'] for r in recent]
train_windows=full['cohorts']['train']['windows'];total_steps=math.ceil(train_windows/full['recipe']['effective_batch'])*full['recipe']['epochs']
summary=dict(captured_ist=datetime.datetime.now(ZoneInfo('Asia/Calcutta')).strftime('%Y-%m-%d %H:%M:%S IST'),status=full['status'],latest_step=len(updates),latest_validation_step=validations[-1]['step'],steps_per_epoch=train_windows//4,total_steps=total_steps,epochs_seen=len(updates)/(train_windows/4),planned_progress_percent=100*len(updates)/total_steps,processed_input_tokens=sum(r['input_tokens'] for r in updates),supervised_target_tokens=sum(r['target_tokens'] for r in updates),processed_windows=len(updates)*4,baseline_panel_nll=initial['nll'],latest_panel_nll=latest['nll'],panel_nll_reduction_percent=100*(1-latest['nll']/initial['nll']),baseline_task_mean_nll=initial['task_mean_nll'],latest_task_mean_nll=latest['task_mean_nll'],task_mean_reduction_percent=100*(1-latest['task_mean_nll']/initial['task_mean_nll']),baseline_perplexity=math.exp(initial['nll']),latest_perplexity=math.exp(latest['nll']),since500_reduction_percent=100*(1-latest['nll']/first_periodic['nll']),last_interval_reduction_percent=100*(1-latest['nll']/validations[-2]['metrics']['nll']),validation_checks_strictly_decreasing=all(a['metrics']['nll']>b['metrics']['nll'] for a,b in zip(validations,validations[1:])),first128_training_nll=weighted(updates[:128]),latest128_training_nll=weighted(updates[-128:]),all_losses_and_gradients_finite=True,zero_gradient_steps=0,gradient_median=statistics.median(grads),gradient_p95=quantile(grads,.95),gradient_max=max(grads),gradient_fraction_above_clip=sum(g>1 for g in grads)/len(grads),recent_gradient_median=statistics.median(recent_grads),recent_gradient_p95=quantile(recent_grads,.95),recent_gradient_max=max(recent_grads),lr=updates[-1]['lr'],first_lr=updates[0]['lr'],train_loss_min=min(r['loss'] for r in updates),train_loss_max=max(r['loss'] for r in updates),families_improved=sum(s['latest']<s['baseline'] for s in slices if s['name'].startswith('family:')),family_count=sum(s['name'].startswith('family:') for s in slices))
result=dict(summary=summary,baseline_proof=dict(source_sha256=full['source_sha256'],same_base_config=True,identical_input_hashes=True,identical_panel_task_ids=True,identical_panel_counts_and_slices=True,recipe_differences=recipe_diff,baseline_source=str(base_path),baseline_source_sha256=hashlib.sha256(base_bytes).hexdigest(),validation_selection='Deterministic validation_sample with identical data and trainer source. Panel scores match native zero-update control exactly.'),validation=[dict(step=r['step'],nll=r['metrics']['nll'],task_mean_nll=r['metrics']['task_mean_nll'],action=r['metrics']['groups']['kind:action']['nll'],summary=r['metrics']['groups']['kind:summary']['nll']) for r in validations],full_validation=[dict(step=r['step'],nll=r['metrics']['nll'],windows=r['metrics']['windows'],tasks=r['metrics']['tasks']) for r in full_points],training_bins=bins,slices=slices,source_snapshot=dict(path=str(source),bytes=len(complete),sha256=hashlib.sha256(complete).hexdigest(),trailing_partial_bytes_excluded=len(raw)-len(complete)),limitations=['Fixed64 external panel, with only2–15 tasks per family; first full300-task post-training validation awaits epoch1','Teacher-forced action loss includes command formatting; reasoning versus formatting gains are not separated','No executed coding accuracy measured for this checkpoint','First128 versus recent128 training batches differ; training loss reduction is descriptive, not a matched generalization estimate','No per-task loss file for bootstrap confidence intervals; no statistical confidence bound claimed'])
(output/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(summary,indent=2))
print('validation curve',result['validation'])
print('slice changes',[(s['name'],round(s['reduction_percent'],2),s['tasks']) for s in slices])
