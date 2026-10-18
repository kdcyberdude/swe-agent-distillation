"""Prepare one actual production3D versus2D diagnostic per architecture."""
import hashlib,json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[3]
PREP=BASE/'preparation/native_decode_3d_2d_v48'
PREP.mkdir(exist_ok=False)
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
assert '4 passed' in (BASE/'preparation/native_decode_CPU_v48.txt').read_text()
contract=dict(reason='V44/V46 omitted all native3D parameters, so they timed2D. The installed backend uses3D with16 FP32 segments forB<=128, and original ModelConfig reports8Q/1KV/padded head512. Real ADK traces contain reduce_segments. Compare these exact native paths before replacing production attention.',
    input='Original V27 represented BF16 Q/K/V,64 actual FP64 query rows repeated intoB128 physically disjoint prefix contexts1..8192. Original mask/scale/causality/head shapes. No KV pruning/repacking/precision change.',
    control='Explicit threshold128,segments16,softmax output scratch128x8x16x512 FP32/max and expsum128x8x16 FP32. Candidate omits optional3D parameters, selecting original2D kernel. Allocation excluded as both real metadata buffers are persistent.',
    tolerance='Unchanged V31 RMS<=.0078125/max excess beyond nearest-BF16 rounding<=.0625*referenceRMS/candidate-to-native RMS<=.015625; finite BF16. Same FP64 exact tensors and checksum guards.',
    verification='4 native-image CPU guards pass, including actual unified_attention signature binding and all scratch shapes/types plus invalid-layout rejection. Installed source hashes/selectors and original checkpoint ModelConfig metadata retained.',
    resources='Two jobs: physicalGPU0/2 explicit UUIDs,4CPU/22GiB container/24GiB queue/380s+20cleanup/420s outer, noGPU6. Only operation eager and graph timing with10warm/10evicted alternate repeats. Stop slower/failing paths; no full-model or600s qualification.',
    next_gate='Promising results still require authentic late32K capture and arithmetic/full-model/quality checks; this is not MFU evidence.')
write(PREP/'prospective_contract.json',contract)
write(PREP/'original_model_config_metadata.json',dict(image='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399',checkpoint_config_sha256='d1b2018bd9bd9459ce40b2998c0e32ab7df693053520cfbcdcf47a93cd4410d7',constructor="ModelConfig(model='/model',max_model_len=32768,dtype='bfloat16',trust_remote_code=True)",parallel='TP1/PP1',observed_stdout="NATIVE_ARCH_METADATA {'head_size': 512, 'num_attention_heads': 8, 'num_kv_heads': 1}",CPU_only=True))
for arch in ('sm120','sm89'):
    old=BASE/'preparation/decode_tensorcore_window_v46'
    job,spec=read(old/f'{arch}_job.json'),read(old/f'{arch}_spec.json')
    spec['work']=f'/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/decode_native_3d_2d_{arch}_v48/work'
    spec['container']=f'gemma-qat-native-decode-{arch}-v48'
    additions=[BASE/'preparation/native_decode_CPU_v48.txt',BASE/'preparation/native_decode_selector_v48.txt',BASE/'preparation/decode_path_scope_erratum_v48.json',PREP/'prospective_contract.json',PREP/'original_model_config_metadata.json',Path(__file__)]
    spec['source_sha256']={p:sha(Path(p)) for p in spec['source_sha256']}
    spec['source_sha256'].update({str(p):sha(p) for p in additions})
    write(PREP/f'{arch}_spec.json',spec)
    job['label']=f'adk-e2b-qat-paged-decode-native3d-vs2d-b128-{arch}-20261017-v48'
    job['source_sha256']={p:sha(Path(p)) for p in job['source_sha256'] if not p.endswith(f'{arch}_spec.json')}
    job['source_sha256'].update(spec['source_sha256']);job['source_sha256'][str(PREP/f'{arch}_spec.json')]=sha(PREP/f'{arch}_spec.json')
    job['command'][3]=str(PREP/f'{arch}_spec.json')
    job['decision']=contract['reason']+' '+contract['resources']+' '+contract['next_gate']
    write(PREP/f'{arch}_job.json',job)
print('Prepared both bounded jobs after4 CPU checks; not submitted.')
