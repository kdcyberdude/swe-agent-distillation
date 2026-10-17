"""Read-only stdlib source/checkpoint-header provenance, without tensor loading."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(root):
    specpath=root/'benchmarks/training_perf/research/inference_mirage_qwen_functional_20261016_v2.json'
    quality=json.loads(specpath.read_text());model=Path(quality['engine_config']['model'])
    indexpath=model/'model.safetensors.index.json';index=json.loads(indexpath.read_text())['weight_map']
    names=[n for n in index if n.startswith(('mtp.', 'model.language_model.layers.0.linear_attn.', 'model.language_model.layers.0.mlp.'))]
    metadata={};headers={}
    for name in names:
        path=model/index[name]
        if path not in headers:
            with path.open('rb') as stream:
                length=struct.unpack('<Q',stream.read(8))[0]
                if length>16*1024*1024:raise ValueError('Unexpectedly large checkpoint header')
                raw=stream.read(length)
            if len(raw)!=length:raise ValueError('Truncated checkpoint header')
            headers[path]=(json.loads(raw),hashlib.sha256(raw).hexdigest())
        row=headers[path][0][name]
        metadata[name]=dict(file=index[name],dtype=row['dtype'],shape=row['shape'],data_offsets=row['data_offsets'])
    if metadata['mtp.fc.weight']['dtype']!='BF16' or metadata['mtp.fc.weight']['shape']!=[5120,10240]:
        raise ValueError('Original trained MTP fc checkpoint representation changed')
    base=root/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    required=['model_executor/models/qwen3_5.py','model_executor/models/qwen3_5_mtp.py',
        'model_executor/layers/layernorm.py','model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py',
        'model_executor/layers/mamba/mamba_utils.py','v1/worker/mamba_utils.py',
        'third_party/flash_linear_attention/ops/fused_recurrent.py',
        'v1/spec_decode/llm_base_proposer.py','v1/spec_decode/eagle.py','v1/spec_decode/metadata.py',
        '_custom_ops.py']
    sources={str(base/name):sha(base/name) for name in required}
    sources.update({str(p):sha(p) for p in [specpath,indexpath,model/'config.json',Path(__file__)]})
    # This checks concrete original native operations. It is not a GPU or image equivalence test.
    gdn=(base/required[3]).read_text();mtp=(base/required[1]).read_text();state=(base/required[4]).read_text()
    checks=dict(actual_native_MTP_GDN_operator='ops.fused_gdn_decode_post_conv_mtp(' in gdn,
        actual_trained_layer_modulo='spec_step_idx % self.num_mtp_layers' in mtp,
        actual_embedding_hidden_concat='torch.cat([inputs_embeds, hidden_states], dim=-1)' in mtp,
        actual_temporal_copy_accepted_offset='cur_block_idx + num_accepted_tokens - 1' in state)
    if not all(checks.values()):raise ValueError('Native source contract changed')
    return dict(CPU_only=True,CUDA_imports=0,model_tensor_bytes_loaded=0,checks=checks,
        header_scope='Safetensors JSON headers only. These hashes bind metadata, not whole original weight bytes; reuse existing independently audited checkpoint byte hashes for qualification.',
        checkpoint_tensors=metadata,header_sha256={str(p):v[1] for p,v in headers.items()},source_sha256=sources,
        source_scope='Actual host-installed v0.30 sources. A future GPU admission must bind these to the serving image or reuse an existing exact image source audit; no unverified whole-package equivalence claim.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.write_text(json.dumps(inspect(a.root),indent=2)+'\n')
