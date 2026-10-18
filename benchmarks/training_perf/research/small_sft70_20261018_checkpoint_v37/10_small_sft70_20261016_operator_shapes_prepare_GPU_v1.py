"""Primary-agent preparation only, after the profiling CPU receipt passes."""
import hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';O=R/'benchmarks/results/training_perf/small_sft70_20261016';Q=R/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
label='small-sft70-operator-shapes-CPU-20261018-v2';job=Q/label
receipt=read(job/'receipt.json');assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
proof=O/'operator-shapes-CPU-v2';result=read(proof/'result.json');assert result['passed'] and len(result['commands'])==3 and all(r['exit_code']==0 for r in result['commands'])
suites=ET.parse(proof/'pytest.xml').getroot();tests=list(suites.iter('testcase'));assert len(tests)==7 and not list(suites.iter('failure')) and not list(suites.iter('error')) and not list(suites.iter('skipped'))
for i in (1,2):assert 'CUDA_UNINITIALIZED' in (proof/f'command{i}.stdout').read_text()
for digest in read(job/'job.json')['source_sha256'].values():assert sha(job/'sources'/digest)==digest
m=read(O/'small-sft70-compressed-MLP-scratch-nsys-20261018-v1.json')
assert all(sha(Path(n))==s for n,s in m['source_sha256'].items())
m['label']='small-sft70-operator-shapes-nsys-20261018-v1';m['command'][1]=str(H/'small_sft_operator_shapes_nsys.py');m['command'][3]=str(O/'operator-shapes-nsys-v1')
paths=[H/n for n in ('small_sft_operator_shapes.py','small_sft_operator_shapes_profile.py','small_sft_operator_shapes_nsys.py','small_sft_operator_shapes_cpu.py','test_small_sft_operator_shapes.py')]
paths += [R/'benchmarks/.venv/lib/python3.12/site-packages/torch/autograd/profiler.py',O/'operator_shapes_profile_reason_v1.json',O/'operator_shapes_CPU_prerequisite_correction_v1.json',proof/'result.json',proof/'pytest.xml',job/'job.json',job/'launch.json',job/'receipt.json',Path(__file__)]
m['source_sha256'].update({str(p):sha(p) for p in paths})
m['decision']='After7CPUannotationlifecycle/rank/NCCL/sourceinverse/recipe/command regressions and2CLIhelpCUDAuninitialized: ONE unchanged currentqualified compressedMLPscratch/attention3+MLP5/R12288 modelwarm+1measured update underCUDA+NVTX operator/inputshape annotation. Manualemit_nvtx starts afterranksetdevice/beforeNCCL and exitsafterworker; no updateinternalobserverfences/views/copies/arithmetic edits orautomaticimportflag. ExistingMLPscopes retained. Bounds240s/210schild/24CPU4math128GiB/all0-5exclusive/no6/1GiBoutput/original30-23GiBcombined+32000-24576MiBphysical. Prior437sourcepins unchanged plusobserver/Torchprofiler/CPUproof/research. Diagnostic only. Next strict original400finite/equalreplica/cache/PLE/work/8stores/memory/source/lifecycle gates andvendoroperator-shapeattribution. No MFU/numeric/quality/criticalpath claim from trace. Stateexports are disposable only aftervalidation+sourcecommit+liveguards; preservecanonicalcontrols, quality, models/data/inference.'
assert not (O/'operator-shapes-nsys-v1').exists()
p=O/'operator_shapes_GPU_manifest_v1.json';p.open('x').write(json.dumps(m,indent=2)+'\n');print(json.dumps(dict(manifest=str(p),source_pins=len(m['source_sha256']))))
