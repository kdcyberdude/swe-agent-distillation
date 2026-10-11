"""Closed BF16 operand diagnostics and a held sparse operation decision."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import struct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RESULTS=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
NATIVE=RESULTS/'baseline32k-large-grpo-native-layer0-KV-correspondence-v1/worker/native-layer0-KV-witness.json'
LEARNER=RESULTS/'baseline32k-large-grpo-original-first-wave-passive-learner-KV-q-diagnostic-v13/worker/rank1.learner-layer0-KV-witness.json'
READOUT=HERE/'baseline32k-large-grpo-cycle-cost-screen-readout-v13.json'
OUTPUT=HERE/'baseline32k-large-grpo-layer0-operand-localization-v1.json'
def read(path):return json.loads(path.read_text())
def ref(path):return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def floating(word):return struct.unpack('<f',struct.pack('<I',word<<16))[0]
def ordered(word):return 0x8000-(word&0x7fff) if word&0x8000 else 0x8000+word
def witness(path):
    value=read(path);raw=bytes.fromhex(value['BF16_KV_hex'])
    assert len(raw)==16384 and hashlib.sha256(raw).hexdigest()==value['BF16_KV_sha256']
    words=struct.unpack('<8192H',raw)
    assert all(math.isfinite(floating(word)) for word in words)
    return words
def analyze(native,learner,start):
    pairs=[(native[h*512+d],learner[h*512+d]) for h in range(16) for d in range(start,start+256)]
    distances=[abs(ordered(a)-ordered(b)) for a,b in pairs];ranked=sorted(distances)
    def row(index):
        a,b=pairs[index];actual,control=floating(b),floating(a)
        return dict(head=index//256,dimension=index%256,native=control,learner=actual,
            absolute_error=abs(actual-control),BF16_lattice_steps=distances[index],native_bits=a,learner_bits=b)
    heads=[]
    for h in range(16):
        values=pairs[h*256:(h+1)*256]
        denominator=sum(floating(a)**2 for a,b in values)
        heads.append(dict(head=h,relative_L2=math.sqrt(sum((floating(b)-floating(a))**2 for a,b in values)/denominator),
            numeric_sign_changes=sum(floating(a)*floating(b)<0 for a,b in values)))
    return dict(elements=4096,exact_bits=sum(a==b for a,b in pairs),
        numeric_sign_changes=sum(floating(a)*floating(b)<0 for a,b in pairs),
        BF16_lattice_steps_histogram={str(limit):sum(distance<=limit for distance in distances) for limit in (0,1,2,4,8,16)},
        BF16_lattice_steps_P50=ranked[2048],BF16_lattice_steps_P90=ranked[3686],
        BF16_lattice_steps_P99=ranked[4055],BF16_lattice_steps_max=ranked[-1],
        largest_absolute_errors=[row(i) for i in sorted(range(4096),key=lambda i:abs(floating(pairs[i][1])-floating(pairs[i][0])),reverse=True)[:8]],
        largest_lattice_distances=[row(i) for i in sorted(range(4096),key=lambda i:distances[i],reverse=True)[:4]],
        per_head=heads,scope='Signed monotone BF16 encoding distance; many steps near zero can have tiny absolute error. This is not a numerical acceptance tolerance.')
def main():
    readout=read(READOUT)
    assert readout['native_vs_learner_KV_comparison_admitted'] and all(row['learner_observer_calibrated'] for row in readout['ranks'])
    a,b=witness(NATIVE),witness(LEARNER)
    sources=[Path(__file__).resolve(),NATIVE,LEARNER,READOUT,
        HERE/'baseline32k-large-grpo-cycle-cost-screen-readout-v13.py',
        ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py',
        ROOT/'grpo_workstation_lab/adapters/qat_recomputed_qv_norm_policy_v1.py',
        ROOT/'grpo_workstation_lab/adapters/qat_actor_eager_native_norm_forward_v1.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/ir/ops/layernorm.py']
    value=dict(checked_at_UTC=datetime.now(timezone.utc).isoformat(),native_and_learner_controls_reproduced=True,
        current_single_row_K=analyze(a,b,0),current_single_row_V=analyze(a,b,256),
        interpretation='There is a measured pre-attention difference at row1609. Its contribution to the1.7453 q gap is unknown; K/V differences alone do not establish a kernel, normalization or RoPE error.',
        native_pre_QKV_input_retained=False,native_raw_QKV_projection_retained=False,
        learner_pre_QKV_input_retained=False,learner_raw_QKV_projection_retained=False,
        actual_whole_window_KV_and_query_retained=False,
        reader_publication_failure=dict(command='readout-v13.py --closed-readout',exit_code=1,
            location='line100, trailing JSON display after worker.write(OUTPUT,value)',
            error="AttributeError: module 'baseline32k-large-grpo-cycle-cost-screen-worker-v10' has no attribute 'json'",
            durable_report=ref(READOUT),original_GPU_result_overridden=False,evidence_rerun_required=False),
        cheapest_next_test=dict(default_off=True,dispatch_allowed=False,kind='sparse represented-input operation reference, not a full model rerun',
            decision='Separate standalone native-IR vs C input/k/v normalization and Marlin M geometry on identical BF16 operands before further full-model observer runs.',
            represented_input='Original retained learner scaled embedding at1609, equal to separate checkpoint-row CPU reference. Actual native pre-QKV input remains unknown.',
            sparse_weights_needed=['layer0 input_layernorm BF16 scale5376','layer0 k_norm BF16 scale256',
                'layer0 QKV packed/scales in original group order, N16384 K5376'],
            proposed_sparse_checkpoint_bytes=16384*5376*9//16+2*(5376+256),
            matrix_shapes=dict(native_actual_scheduled_M=394,learner_q_v_chunk_M=[1024,622],learner_k_full_M=1646,fused_N=16384,K=5376),
            references='Common represented BF16 row and identical checkpoint packed/scales. FP32 dequantized tiled dot/reduction reference, noTF32/noFP64/no full model copy. Distinct M tests are operation diagnostics, not native-body attribution.',
            proposed_budget=dict(queue_seconds=120,CPU_threads=2,RAM_GiB=4,active_GPU='root assignment pending',GPU_memory_MiB=4096,disk_MiB=64),
            mathematical_contract='Same direct native BF16 value paths and same represented row for each endpoint; preserve original atomic-add=False/use_fp32_reduce=True. Declare operation tolerances before measurement, retain top errors and raw outputs.',
            before_GPU_dependencies=['Root authority for bounded sparse checkpoint extraction and exact original packed/scales binding.',
                'Identify accessible actual native pre-QKV row via passive ordinary hook/current tensor without compiled return change; otherwise explicitly retain unknown.',
                'Source/CPU codec proof for sparse dequantization and Marlin shape routes, operation tolerance declaration, exact leases.'],
            alternate_fullmodel_observer='Only if operation evidence is insufficient: passive existing layer0 input/qkv/knorm tensors, same native q/full sampler/finalhidden/cache and learner control calibration mandatory. No auxiliary compiled return or blind mask/norm variants.'),
        backward_steps=0,optimizer_steps=0,new_rollouts=0,fullcycle_qualified=False,numerical_qualified=False,
        evidence=[ref(path) for path in sources])
    with OUTPUT.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(output=ref(OUTPUT),K_ULP_P90=value['current_single_row_K']['BF16_lattice_steps_P90'],
        V_ULP_P90=value['current_single_row_V']['BF16_lattice_steps_P90'])))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed-analysis',action='store_true')
    if parser.parse_args().closed_analysis:main()
    else:print('{"default_off":true,"GPU_framework_calls":0}')
