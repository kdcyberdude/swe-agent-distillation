"""Primary-agent grouped-cost preparation after strict profile closure."""
import hashlib,json
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';O=R/'benchmarks/results/training_perf/small_sft70_20261016';Q=R/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
label='small-sft70-operator-shapes-readout-CPU-20261018-v1';job=Q/label;receipt=read(job/'receipt.json');assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
folder=O/'operator-shapes-nsys-stats-v1';result=read(folder/'result.json');assert result['passed'];summary=O/'operator_shapes_nsys_summary_v1.json';assert sha(summary)==result['operator_summary_sha256'] and read(summary)['passed']
assert read(O/'operator_shapes_model_integrity_closed_v1.json')['passed']
for p,meta in result['reports'].items():assert sha(Path(p))==meta['sha256']
paths=[H/n for n in ('small_sft_operator_shapes_costs.py','test_small_sft_operator_shapes_costs.py','small_sft_operator_shapes_costs_cpu.py','small_sft_operator_shapes_summary.py','small_sft_async_peer_forward_nsys_summary.py','small_sft_head_pair_timeline.py')]
paths += [job/'job.json',job/'launch.json',job/'receipt.json',folder/'result.json',O/'operator_shapes_model_integrity_closed_v1.json',O/'operator_shapes_grouping_reason_v1.json',Path(__file__)]
# CSV and raw summary payloads remain in place; pinned result metadata binds their digests.
pins={str(p):sha(p) for p in paths}
m=dict(label='small-sft70-operator-shapes-costs-CPU-20261018-v1',kind='cpu',gpus=[],cpu_threads=2,worker_threads=2,max_ram_gib=4,timeout_seconds=100,command=[str(R/'benchmarks/.venv/bin/python'),str(H/'small_sft_operator_shapes_costs_cpu.py'),'--output',str(O/'operator-shapes-costs-CPU-v1')],source_sha256=pins,decision='Afterstrict400state/cache/PLE/work/memory/observer/source/vendorclosureterminal0: fourcaptured-format regressions thenfoldseq/op_id/input_op_idsonlyfromoperatorgroupinglabels; retainshapes/kernel/physicalvendoridentity. PrivateFunctionTypeglobalsleavepinnedreaderunchanged. Everyoldwindow/allGPUactivity/MLPlegacy+nestedphase/count/sum/union/shapecoverage mustreproduce EXACTLY; rawreportSHAequalclosedsummary. CPU2math2host4GiB100s/2x45schild/noGPU, no modelstates/rawtrace/CSVduplicated into sourcearchives. Costcategories mayoverlap andkernelcountsarenotlogicalGEMMcounts; no MFU/criticalpathsavings/FLOPrateclaim.')
p=O/'operator_shapes_costs_CPU_manifest_v1.json';p.open('x').write(json.dumps(m,indent=2)+'\n');print(json.dumps(dict(manifest=str(p),source_pins=len(pins))))
