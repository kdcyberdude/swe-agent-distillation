"""Original QAT safetensors JSON headers and native source provenance only."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from tasks import descriptor


def inspect(root):
    model=root/'models/gemma-4-31b-it-qat-w4a16-ct';config=model/'config.json'
    settings=json.loads(config.read_text());quant=settings['quantization_config'];weight=quant['config_groups']['group_0']['weights'];text=settings['text_config']
    if ((quant['format'],weight['num_bits'],weight['group_size'],weight['symmetric'],weight['strategy'],weight['dynamic']) !=
        ('pack-quantized',4,32,True,'group',False) or (text['hidden_size'],text['intermediate_size'],text['num_hidden_layers'])!=(5376,21504,60)):
        raise ValueError('Original Gemma31B group32 symmetric static QAT checkpoint changed')
    path=model/'model.safetensors'
    with path.open('rb') as stream:
        length=struct.unpack('<Q',stream.read(8))[0]
        if length>32*1024*1024:raise ValueError('Unexpected checkpoint header size')
        raw=stream.read(length)
    if len(raw)!=length:raise ValueError('Truncated safetensors JSON header')
    header=json.loads(raw);selected={}
    for layer in (0,15,35,55):
        prefix=f'model.language_model.layers.{layer}.mlp.down_proj.'
        for suffix,dtype,shape in [('weight_packed','I32',[5376,2688]),('weight_scale','BF16',[5376,672])]:
            name=prefix+suffix;row=header[name]
            if row['dtype']!=dtype or row['shape']!=shape:raise ValueError('Original packed/scale tensor dimensions changed')
            selected[name]=row
    base=root/'benchmarks/.venv/lib/python3.12/site-packages'
    sources=[base/'compressed_tensors/compressors/pack_quantized/helpers.py',
        base/'vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py',
        base/'vllm/model_executor/kernels/linear/mixed_precision/marlin.py',
        base/'vllm/model_executor/layers/quantization/utils/marlin_utils.py',
        Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/mirage/src/kernel/task_register.cc'),config,Path(__file__)]
    prep=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
    floor=prep/'31b_full_input_BF16_representation_floor_v1.json'
    failure=prep/'31b_full_input_projection_failure_audit_v1.json'
    floor_data=json.loads(floor.read_text());failure_data=json.loads(failure.read_text())
    if floor_data['limit_attainable_by_any_BF16_output'] or failure_data['experimental_partition_executed']:
        raise ValueError('Retained failure evidence contract changed')
    sources.extend([floor,failure])
    return dict(CPU_only=True,model_tensor_bytes_loaded=0,CUDA_imports=0,
        header_sha256=hashlib.sha256(raw).hexdigest(),header_bytes=length,original_tensors=selected,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        descriptor_SM89=descriptor(1,5376,21504,target_cc=89),descriptor_SM120=descriptor(1,5376,21504,target_cc=120),
        precision_scope='Original packedI32 andBF16scale metadata only; no denseweight serving replacement. Native loader post-load Marlin-repacked tensors are a separate physical layout requiring explicit provenance.',
        retained_failure=dict(nativeTP2_control_failed=True,experimental_fullinput_partition_executed=False,
            layer35_nearestBF16_floor=floor_data['minimum_possible_max_error_over_reference_RMS'],unchanged_limit=.1,
            gate_relaxation=False,why_no_duplicate_GPU_probe='Any BF16 result at the retained layer35 coordinate fails the unchanged maxAbs/RMS gate; do not repeat unchanged control or promote another task from bit fixtures.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.write_text(json.dumps(inspect(a.root),indent=2)+'\n')
