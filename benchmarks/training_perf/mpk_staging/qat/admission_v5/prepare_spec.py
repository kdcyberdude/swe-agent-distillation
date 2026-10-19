"""Draft an admission or freeze only after actual Task126 stage4 CPU gates close."""
import argparse,hashlib,json
from pathlib import Path
HERE=Path(__file__).parent.resolve()
ROOT=HERE.parents[4]
PREP=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def draft():
    return dict(frozen=False,GPU_uuid=UUID,queue_label='UNFROZEN-adk-qat-task126-stage4-sm120',runtime_spec_path='UNFROZEN-runtime-spec.json',runtime_spec_sha256='UNFROZEN',
        tiny_inputs=str(ART/'mpk_cpu_qat_device_v2/tiny_original_inputs_v3'),FP64_audit=str(PREP/'mpk_cpu/qat/device_v2/tiny_original_FP64_audit_v3.json'),
        runtime_factory_source=str(ROOT/'benchmarks/training_perf/mpk_staging/runtime_factory_v1/factory.py'),source_sha256={},
        resources=dict(GPUs=1,CPU_cores=8,RAM_bytes=16*1024**3,timeout_seconds=300),
        required_closed_CPU_gates=['Actual stage4 exact extension CPU image import','Actual QAT two-tile codegen from original input metadata','Whole QAT generated ONEPASS worker SM120 compile with native Marlin headers/Torch include/macro','Actual whole QAT worker static+dynamic shared/register/occupancy audit, separately from E2B'],
        runtime_spec_template=dict(schema='mirage-b1-onepass/v1',mode='onepass',role='qat-two-tile',GPU_uuid=UUID,num_workers=4,num_local_schedulers=4,num_remote_schedulers=0,context_length=32768,compaction_tokens=24576,use_cutlass_kernel=False,profiler_layout='global-split-blocks/v1',profiler_events_per_block=64,outputs={'tile0':{'shape':[1,64],'dtype':'bfloat16'},'tile1':{'shape':[1,64],'dtype':'bfloat16'}},
            mirage_python_path=str(ART/'mpk_staging_v4/source/python'),dependency_manifest_path=str(ART/'runtime_dependencies_v2/manifest.json'),stage_extension_path='UNFROZEN-stage4-extension',image_id='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399',output_dir='UNFROZEN-artifact-run-output',trace_name='UNFROZEN-output/task126_trace',source_sha256={}))
def freeze(runtime_path,gate_path):
    # Primary creates a normalization receipt binding actual retained proofs.
    gate=json.loads(gate_path.read_text());runtime=json.loads(runtime_path.read_text())
    required=('actual_stage4_image_import_passed','original_QAT_two_tile_codegen_passed','actual_QAT_worker_SM120_compile_passed','actual_QAT_worker_resource_gate_passed')
    if not all(gate.get(k) is True for k in required) or gate.get('stage_mutating') is not False:raise ValueError('Actual immutable stage4 QAT CPU gates are incomplete')
    if gate['runtime_spec_sha256']!=sha(runtime_path):raise ValueError('Gate receipt does not bind exact runtime spec')
    for path,digest in gate['evidence_sha256'].items():
        if sha(path)!=digest:raise ValueError('Actual CPU gate evidence changed')
    if not gate['evidence_sha256']:raise ValueError('Actual retained proof artifacts required')
    if runtime['role']!='qat-two-tile' or runtime['GPU_uuid']!=UUID:raise ValueError('PhysicalGPU1 original QAT role required')
    out=draft();out.pop('runtime_spec_template');out.update(frozen=True,queue_label=runtime['queue_label'],runtime_spec_path=str(runtime_path.resolve()),runtime_spec_sha256=sha(runtime_path),gate_receipt=str(gate_path.resolve()))
    directory=Path(out['tiny_inputs']);manifest=json.loads((directory/'manifest.json').read_text())
    paths=[HERE/'screen.py',HERE/'bind_graph.py',HERE/'native_control.py',HERE/'prepare_spec.py',Path(out['runtime_factory_source']),runtime_path,gate_path,directory/'manifest.json',Path(out['FP64_audit'])]
    paths+=[directory/manifest['activation']['path']]+[directory/r['path'] for t in manifest['tiles'] for r in t['files'].values()]
    out['source_sha256']=dict(runtime['source_sha256'])|gate['evidence_sha256']|{str(p.resolve()):sha(p) for p in paths}
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runtime-spec',type=Path);p.add_argument('--gate-receipt',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if bool(a.runtime_spec)!=bool(a.gate_receipt):raise ValueError('Freeze requires both exact runtime spec and closed actual CPU gate receipt')
    value=freeze(a.runtime_spec,a.gate_receipt) if a.runtime_spec else draft();a.output.write_text(json.dumps(value,indent=2)+'\n')
