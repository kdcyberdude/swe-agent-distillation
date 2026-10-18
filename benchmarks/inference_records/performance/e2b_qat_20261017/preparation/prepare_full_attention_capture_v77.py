"""Prepare an actual complete natural-prefix capture for long-context decode checks."""
import hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5];BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/full_attention_capture_v77'
ART=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_full_attention_capture_v77')
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
assert '23 passed' in (BASE/'preparation/full_attention_capture_v76_CPU.txt').read_text()
old=read(BASE/'preparation/actual_projection_attention_capture_v27/spec.json')
requests=Path(old['requests']);assert sha(requests)==old['requests_sha256']
length=max(len(r['prompt_token_ids']) for line in requests.read_text().splitlines() if (r:=json.loads(line))['dataset']=='retrieval')
assert length==31485
PREP.mkdir();ART.mkdir()
source=ROOT/'benchmarks/training_perf/inference_adk_qat_capture.py'
for target in (PREP/'capture.py',ART/'capture.py'):shutil.copyfile(source,target)
contract=dict(reason='Production3D versus2D local decode passed original8K BF16/FP64 checks and was faster in the operation probe, but requires genuine late32K coverage before integration. Original V27 captured only the first8192 queries/keys; it cannot establish this.',
    input='One unchanged original31485-token natural retrieval prompt from the frozen QAT reference inputs; select only dataset/index/prompt IDs, excluding labels/tests. Original QAT checkpoint/config hashes, TP1, BF16 and exact native scale/mask/softcap remain fixed. Eager, no APC, one output token.',
    capture='Retain every consecutive actual local0/global14 Q/K/V/native-output chunk after native norm/RoPE, including the final short chunk. All attention tensors must have31485 rows. Original six projection fixtures remain first8192. No synthetic context extension, padded useful work, teacher data or candidate kernel.',
    CPU='23 actual native-Torch capture/runner tests pass: copied tensors, consecutive chunks and partial tail, missing/extra rows, precision, native named RPC, lease/source flags. A prior CPU collection failure from the installed benchmarks package shadow is retained; the successful fixture explicitly binds the repository namespace.',
    resources='Single physicalGPU0 only/exclude6;4CPU/24GiB container/26GiB queue;380s internal plus cleanup/420s outer. Model checkpoint hashing/loading and copies included in capture cost. No parallel GPU capture during a controlled performance window; existing queue owners retain priority.',
    numerical='Before any candidate: CPU FP64 references from exactly the represented BF16 Q/K/V,64 original rows spanning the complete prefix, all original valid keys and every output column. Retain original raw gate and unchanged V31 representation-aware budget: raw RMS<=.0078125, maximum error excess over nearest-BF16 output rounding<=.0625 reference RMS; candidate/native RMS<=.015625; finite BF16. No tolerance changes after observing this capture.',
    qualification='Capture only, no performance/quality/MFU claim. Then verify production3D/2D on both SM120 andSM89 with physically disjoint page layouts, original valid context lengths, eager/graph outputs and warm/evicted timings. No local-attention deployment before these checks and a separate full-model/quality comparison.')
write(PREP/'prospective_contract.json',contract)
spec=dict(old,capture_source=str(ART/'capture.py'),work=str(ART/'work'),container='gemma-qat-full-attention-capture-v77',full_attention=True,
    source_sha256={str(p):sha(p) for p in [source,ART/'capture.py']},scope=contract['capture'])
write(PREP/'spec.json',spec)
paths=[ROOT/'benchmarks/training_perf'/name for name in ['inference_adk_qat_capture_run.py','inference_adk_qat_capture.py','test_inference_adk_qat_capture.py','test_inference_adk_qat_capture_run.py','gpu_queue.py']]
paths += [ROOT/'benchmarks/gpu_setup/run.py',requests,Path(__file__),PREP/'capture.py',PREP/'spec.json',PREP/'prospective_contract.json',BASE/'preparation/full_attention_capture_v75_CPU.txt',BASE/'preparation/full_attention_capture_v76_CPU.txt',BASE/'preparation/native_decode_3d_2d_v48/prospective_contract.json']
job=dict(label='adk-e2b-qat-full-natural-attention-capture-gpu0-20261017-v77',kind='diagnostic',gpus=[0],cpu_threads=4,worker_threads=4,max_ram_gib=26,timeout_seconds=420,
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(paths[0]),'--spec',str(PREP/'spec.json'),'--output','{output}'],source_sha256={str(p):sha(p) for p in paths},decision=contract['reason']+' '+contract['resources']+' '+contract['qualification'])
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'));from gpu_queue import validate
validate(job);write(PREP/'job.json',job);print('Prepared',PREP/'job.json','pins',len(job['source_sha256']))
