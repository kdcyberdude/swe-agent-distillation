"""Exact BF16 bit packing feasibility; allocated stride stays unchanged."""
import argparse
import hashlib
import json
from pathlib import Path

from inference_adk_qat_attention_probe import sha


def encode(bits):
    import numpy as np
    if bits.dtype!=np.uint16 or bits.size%64:raise ValueError('Require whole64-value BF16 bit blocks')
    blocks=bits.reshape(-1,64);exponent=(blocks>>7)&255;mantissa=blocks&127
    nonzero=exponent!=0
    base=np.where(nonzero,exponent,255).min(1).astype(np.int32)
    base=np.where(nonzero.any(1),base,1)
    maximum=exponent.max(1).astype(np.int32)
    valid=((exponent!=255)&((exponent!=0)|(mantissa==0))).all(1)&(maximum-base<=14)
    metadata=np.where(valid,base,0).astype(np.uint8)
    offsets=np.where(nonzero,exponent.astype(np.int32)-base[:,None],15).astype(np.uint16)
    codes=(mantissa|((blocks>>8)&128)|(offsets<<8)).reshape(-1,16,4)
    packed=np.stack([codes[:,:,0]|((codes[:,:,1]&15)<<12),
                     (codes[:,:,1]>>4)|((codes[:,:,2]&255)<<8),
                     (codes[:,:,2]>>8)|(codes[:,:,3]<<4)],axis=-1).reshape(-1,48)
    payload=blocks.copy();payload[valid,:48]=packed[valid]
    return payload,metadata


def decode(payload,metadata):
    import numpy as np
    words=payload[:,:48].reshape(-1,16,3)
    codes=np.stack([words[:,:,0]&4095,
        (words[:,:,0]>>12)|((words[:,:,1]&255)<<4),
        (words[:,:,1]>>8)|((words[:,:,2]&15)<<8),words[:,:,2]>>4],axis=-1).reshape(-1,64)
    offset=codes>>8
    exponent=np.where(offset==15,0,metadata[:,None].astype(np.uint16)+offset)
    restored=(codes&127)|((codes&128)<<8)|(exponent<<7)
    return np.where(metadata[:,None]!=0,restored,payload).astype(np.uint16)


def controls():
    import numpy as np
    cases=[np.arange(65536,dtype=np.uint16),np.tile(np.array([0,32768],dtype=np.uint16),64),
           np.tile(np.array([1,0x7f7f,0x7f80,0x7fc1],dtype=np.uint16),32)]
    for original in cases:
        payload,metadata=encode(original)
        if not np.array_equal(decode(payload,metadata).reshape(-1),original):
            raise ValueError('Lossless codec fails exhaustive/adversarial BF16 bit control')
    payload,metadata=encode(cases[1]);assert (metadata!=0).all()
    payload,metadata=encode(cases[2]);assert (metadata==0).all()


def main(spec,output):
    import numpy as np
    import torch
    from safetensors import safe_open
    if torch.cuda.is_initialized():raise ValueError('CPU codec initialized CUDA')
    if any(sha(p)!=digest for p,digest in spec['source_sha256'].items()):
        raise ValueError('Lossless-codec source/input contract changed')
    controls();output.mkdir(parents=True,exist_ok=False)
    capture=Path(spec['capture']);manifest=json.loads((capture/'manifest.json').read_text())
    if sha(capture/'projection_inputs.safetensors')!=manifest['tensor_file_sha256']:
        raise ValueError('Original protected represented inputs changed')
    globals_=[(name,meta) for name,meta in manifest['attention'].items() if meta['sliding_window'][0]==-1]
    if len(globals_)!=1:raise ValueError('Require original global14 capture')
    name,meta=globals_[0];reports=[]
    with safe_open(capture/'projection_inputs.safetensors',framework='pt',device='cpu') as file:
        for part in ['k','v']:
            value=file.get_tensor(name+'.'+part)
            if value.dtype!=torch.bfloat16 or tuple(value.shape)!=(31485,512):
                raise ValueError('Original global KV shape/dtype changed')
            bits=value.view(torch.uint16).numpy();payload,metadata=encode(bits)
            reconstructed=decode(payload,metadata)
            if not np.array_equal(reconstructed.reshape(bits.shape),bits):
                raise ValueError('Original BF16 cache bits failed exact roundtrip')
            packed=int((metadata!=0).sum());total=len(metadata)
            original_bytes=bits.nbytes;loaded_bytes=packed*96+(total-packed)*128+metadata.nbytes
            np.savez(output/(part+'_encoded.npz'),payload=payload,metadata=metadata)
            reports.append(dict(part=part,values=bits.size,blocks=total,packed_blocks=packed,
                packed_fraction=packed/total,original_bytes=original_bytes,
                prospective_loaded_bytes=loaded_bytes,prospective_loaded_byte_fraction=loaded_bytes/original_bytes,
                allocated_byte_fraction=(payload.nbytes+metadata.nbytes)/original_bytes,
                original_bits_sha256=hashlib.sha256(bits.tobytes()).hexdigest(),
                reconstructed_bits_sha256=hashlib.sha256(reconstructed.tobytes()).hexdigest(),exact=True))
    ratio=sum(r['prospective_loaded_bytes'] for r in reports)/sum(r['original_bytes'] for r in reports)
    result=dict(CPU_bit_controls_passed=True,
        GPU_initialized=torch.cuda.is_initialized(),codec='BF16 sign/mantissa byte +4-bit exponent offset per64values; raw fallback',
        exhaustive_BF16_patterns=65536,adversarial_zero_subnormal_nonfinite_controls=True,
        original_capture_tensor_sha256=manifest['tensor_file_sha256'],cases=reports,
        aggregate_prospective_loaded_byte_fraction=ratio,feasibility_passed=ratio<=.85,
        scope='CPU-only bit-exact encoding/decoding of every original global14 K/V value. '
        'Metadata0 selects full raw64-value BF16 fallback, otherwise12-bit payload with explicit signed-zero code. '
        'Allocation retains native128-byte block strides plus one metadata byte; this saves no allocated VRAM. '
        'The byte fraction assumes masked/coalesced GPU loads and excludes unpack/write/kernel overhead. '
        'No GPU implementation, output approximation, serving change, accuracy or MFU qualification.')
    (output/'completion.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();main(json.loads(args.spec.read_text()),args.output)
