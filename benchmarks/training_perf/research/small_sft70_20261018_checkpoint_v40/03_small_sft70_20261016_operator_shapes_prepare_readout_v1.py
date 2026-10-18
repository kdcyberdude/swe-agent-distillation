"""Primary-agent preparation after terminal GPU and attribution-CPU proofs."""
import hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';O=R/'benchmarks/results/training_perf/small_sft70_20261016';Q=R/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as stream:
  while block:=stream.read(2**20):h.update(block)
 return h.hexdigest()
label='small-sft70-operator-shapes-nsys-20261018-v1';gpu=Q/label;receipt=read(gpu/'receipt.json');assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
CPU=Q/'small-sft70-operator-shapes-summary-CPU-20261018-v2';assert read(CPU/'receipt.json')['exit_code']==0;proof=O/'operator-shapes-summary-CPU-v2';r=read(proof/'result.json');assert r['passed'] and len(r['ranks'])==6 and all(v['all_activity_totals_match'] and v['legacy_MLP_phase_totals_match'] and v['enclosing_MLP_partition_verified'] for v in r['ranks'])
x=ET.parse(proof/'pytest.xml').getroot();assert len(list(x.iter('testcase')))==7 and not list(x.iter('failure')) and not list(x.iter('error'))
m=read(gpu/'job.json');assert read(gpu/'launch.json')['source_sha256']==m['source_sha256'];assert all(sha(Path(p))==s and sha(gpu/'sources'/s)==s for p,s in m['source_sha256'].items())
profile=O/'operator-shapes-nsys-v1';assert read(profile/'nsys_result.json')['exit_code']==0 and read(profile/'nsys_result.json')['output_bytes']<=2**30
files=[p for p in profile.iterdir() if p.is_file()]+[gpu/n for n in ('job.json','launch.json','receipt.json')]
manifest=O/'operator_shapes_nsys_inputs_v1.json';manifest.open('x').write(json.dumps(dict(files={str(p):sha(p) for p in files},scope='All final profile files/state/trace/receipt hashed afterterminal0; rawtrace/weights notduplicatedintoCPUsourcearchives.'),indent=2)+'\n')
paths=[H/n for n in ('small_sft_operator_shapes_readout.py','small_sft_operator_shapes_summary.py','small_sft_async_peer_forward_nsys_summary.py','small_sft_head_pair_timeline.py','test_small_sft_operator_shapes_summary.py','small_sft_operator_shapes_summary_cpu.py')]
paths += [O/'compressed_MLP_scratch_nsys_integrity_close_v1.py',O/'operator_shapes_attribution_reason_v1.json',O/'operator_shapes_backward_coverage_reason_v1.json',O/'operator_shapes_CPU_closed_v2.json',proof/'result.json',proof/'pytest.xml',CPU/'job.json',CPU/'launch.json',CPU/'receipt.json',gpu/'job.json',gpu/'launch.json',gpu/'receipt.json',manifest,Path(__file__)]
pins=dict(m['source_sha256']);pins.update({str(p):sha(p) for p in paths})
assert all(sha(Path(p))==s for p,s in pins.items())
job=dict(label='small-sft70-operator-shapes-readout-CPU-20261018-v1',kind='cpu',gpus=[],cpu_threads=4,worker_threads=4,max_ram_gib=16,timeout_seconds=180,command=[str(R/'benchmarks/.venv/bin/python'),str(H/'small_sft_operator_shapes_readout.py'),'--output',str(O/'operator-shapes-nsys-stats-v1')],source_sha256=pins,decision='AfterterminalGPU0andCPU7launch-attributiontests/all6legacylabelcounts+sums+unions exactreplay anddisjointnestedkernelconservation: strict original400finite/byteequalreplicas/cache/PLE/work/35layers/8compressedstores/23-30GiB/zeroOOMsource/recipe gates; sixobserverlifecycle/main-sourceSHA proofs. Rawfinalinputs selfverified before/after, no copiedmodelstates/traces intosourcearchive. 4vendorreports90schild onSQLiteanalysiscopy; exactphysicalkernelidentity+APIthreadcontainment givesinneroperator/inputshape plusouterMLPphase; shapeannotationsrequiredall6. CPU4math4host16GiB180s/noCUDA. Diagnostic MLP-centeredwindowexcludesupdateedges, nestedscopesnotadditive, no MFU/criticalpath/hardwarelimit/numericalreference/trainingqualityclaim. Retainrawtrace+allfailures; onlyaftervalidation+sourcecommit+liveguards canprimarydelete6disposablestateexports.')
p=O/'operator_shapes_readout_CPU_manifest_v1.json';p.open('x').write(json.dumps(job,indent=2)+'\n');print(json.dumps(dict(manifest=str(p),source_pins=len(pins))))
