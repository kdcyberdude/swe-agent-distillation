import hashlib,json,pathlib,shutil,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';sys.path.insert(0,str(perf))
from inference_adk_e2b_functional import contract
from inference_e2b_offline_control import INDICES,UUID,validate_inputs
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
reference=perf/'research/inference_adk_e2b_api_functional_20261016_v1.json';old=json.loads(reference.read_text());_,rows,_,_=contract(old)
inputs=[r for r in rows if r['dataset']=='gsm8k' and r['index'] in INDICES];inputs.sort(key=lambda r:r['index'])
provenance=pathlib.Path(old['reference_generation'])/'stock-gpu0/provenance.json';config=json.loads(provenance.read_text())['config']
art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');prepared=art/'e2b_offline_control_v1';prepared.mkdir();frozen=prepared/'inputs';frozen.mkdir()
for name in ['inference_e2b_offline_control.py','inference_bench.py']:shutil.copyfile(perf/name,frozen/name)
inputpath=prepared/'input_contract.json';inputpath.write_text(json.dumps(dict(config=config,gpu_uuid=UUID,requests=inputs),indent=2)+'\n');validate_inputs(json.loads(inputpath.read_text()))
spec=dict(image_id='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399',reference_contract=str(reference),reference_contract_sha256=sha(reference),input=str(inputpath),input_sha256=sha(inputpath),frozen=str(frozen),frozen_sha256={p.name:sha(p) for p in frozen.iterdir()},contract='Only six exact originalofflineB6companions396/402/408/414/420/426 onphysicalGPU0; original0.8/BF16/autoKV/MP0/compilationdefaults/32K/maxseq6/chunk2048/APCoff/fastprefillOFF. Two sameengine native greedy repeats withoriginalseedNone/logprobsNone/natural512stop; actualpromptIDs/workerUUID/zero-preemptions audited. Originalfull1501reference andfailures preserved. No priorwarminghistory replayed, no API/Mirage/fullquality/speed claim. Afterclosedgeneration, independentCPUgrades againstoriginal408correctreference. CPUactualimage tokenizer/config/schema andcontroller/Dockerproof beforeadmission. Costbound600squeue/540sinner/570parent,22CPU195GiBreserved/8CPU32GiBDocker, all0–5reserved/exclude6.')
p=perf/'research/inference_e2b_offline_control_20261016_v1.json';p.write_text(json.dumps(spec,indent=2)+'\n');print(json.dumps(dict(spec=str(p),indices=INDICES,prompt_lengths=[len(r['prompt_token_ids']) for r in inputs],frozen=spec['frozen_sha256'])))
