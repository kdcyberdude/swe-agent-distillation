"""Plot the retained prior-policy trace without treating waits as GPU idle."""
import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

source=HERE/'value_columns_pipeline_cadence_CPU_v1.json';data=json.loads(source.read_text());rows=data['aligned_passes']
span=np.array([row['whole_pipeline_span_ms'] for row in rows])
body=np.array([sum(row['stage_kernel_union_ms']) for row in rows])
head=np.array([row['target_head_kernel_union_ms'] for row in rows])
draft=np.array([row['assistant_proposal_kernel_union_ms'] for row in rows])
gap=span-body-head-draft
assert np.all(gap>=-0.001),('Per-pass intervals exceed aligned pipeline spans',gap.min())
fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained',gridspec_kw={'width_ratios':[2.2,1]})
x=np.arange(len(rows));axes[0].bar(x,body,label='Six target stage kernel unions',color='#416b93')
axes[0].bar(x,head,bottom=body,label='Target vocabulary head',color='#d5972d')
axes[0].bar(x,draft,bottom=body+head,label='Complete draft proposal',color='#569766')
axes[0].bar(x,gap,bottom=body+head+draft,label='Other work / communication / waits',color='#dadde1',hatch='//',edgecolor='#c5c8cc')
axes[0].set_xticks(x,['P' if row['work'].startswith('prefill') else 'D' for row in rows]);axes[0].set_xlabel('Chronological complete passes: P=prefill, D=paired decode')
axes[0].set_ylabel('Rank0 start → final draft end (ms)');axes[0].set_title('Captured pipeline spans and attributed work');axes[0].legend(fontsize=8,loc='upper left')
labels=['Paired decode','1K prefill'];groups=[[i for i,row in enumerate(rows) if row['work']==kind] for kind in ('decode2req_10queries','prefill1024')]
for i,indices in enumerate(groups):
 values=[np.median(array[indices]) for array in (body,head,draft,gap)]
 bottom=0
 for value,color in zip(values,('#416b93','#d5972d','#569766','#dadde1')):
  axes[1].bar(i,value,bottom=bottom,color=color,width=.6);bottom+=value
 axes[1].text(i,np.median(span[indices])+8,f'{np.median(span[indices]):.1f} ms',ha='center',fontsize=10)
axes[1].set_xticks([0,1],labels);axes[1].set_title('Per-category medians');axes[1].set_ylabel('Milliseconds')
for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.set_ylim(0,535)
fig.suptitle('Gemma 31B: captured PP6 latency and kernel work',fontsize=15)
fig.text(.01,-.055,'Prior policy, cold/growing native histories (1,285–3,760 prompt tokens). Gaps can contain other batches, transfers and synchronization;\nthey do not measure GPU idle. Sum of stage kernel unions is not an independently measured critical path or unprofiled throughput.',fontsize=9)
output=HERE.parent/'value_columns_pipeline_cadence_v2.png';fig.savefig(output,dpi=160,bbox_inches='tight');plt.close(fig)
paths=[Path(__file__).resolve(),source,HERE/'analyze_value_columns_pipeline_cadence.py',HERE/'analyze_value_columns_profile.py',HERE/'analyze_cast_pipeline_cadence.py',output]
receipt=HERE/'value_columns_pipeline_cadence_figure_v2.json'
text=json.dumps(dict(figure=str(output),source_sha256={str(path):sha(path) for path in paths},minimum_observed_unattributed_interval_ms=float(gap.min()),new_GPU_jobs=0,performance_gain_qualified=False),indent=2)+'\n'
if receipt.exists():assert receipt.read_text()==text
else:receipt.write_text(text)
print(json.dumps(dict(figure=str(output),minimum_gap_ms=float(gap.min()),complete_passes=len(rows))))
