"""Independent stdlib tiny-export byte closure and FP64 oracle, no GPU imports."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct

spec=importlib.util.spec_from_file_location('sealed_qat_reference',Path(__file__).parents[1]/'representation.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def audit(directory):
    manifest_path=directory/'manifest.json';manifest=json.loads(manifest_path.read_text())
    assert manifest['completed'] and manifest['CPU_only'] and manifest['CUDA_tripwire_installed'] and not manifest['CUDA_initialized']
    assert not manifest['full_model_weights_loaded'] and manifest['source_checkpoint']['payload_bytes_read']==9216
    raw=(directory/'activation.bf16').read_bytes();assert sha(raw)==manifest['activation']['sha256']
    activation=struct.unpack('<128H',raw);rows=[]
    with Path(manifest['source_checkpoint']['path']).open('rb') as source:
        for tile in manifest['tiles']:
            blobs={}
            for name,record in tile['files'].items():
                blob=(directory/record['path']).read_bytes()
                assert len(blob)==record['bytes'] and sha(blob)==record['sha256']
                original=[]
                for part in record['original_ranges']:
                    source.seek(part['offset']);value=source.read(part['bytes']);assert sha(value)==part['sha256'];original.append(value)
                assert b''.join(original)==blob
                blobs[name]=blob
            packed=struct.unpack('<1024i',blobs['packed']);scales=struct.unpack('<256H',blobs['scales'])
            exact=[];rounded=[]
            for n in range(64):
                words=packed[n*16:(n+1)*16];bits=scales[n*4:(n+1)*4]
                exact.append(ref.oracle_dot(activation,words,bits))
                rounded.append(ref.oracle_dot(activation,words,bits,rounded_dequant=True))
            if not all(math.isfinite(v) for v in exact+rounded):raise ValueError('Nonfinite original tiny oracle')
            rms=math.sqrt(math.fsum(v*v for v in exact)/len(exact))
            if not rms:raise ValueError('Zero reference RMS')
            nearest=[ref.bf16_value(ref.bf16_round_bits(v)) for v in exact]
            floor=max(abs(a-b) for a,b in zip(exact,nearest))/rms
            rows.append(dict(tile=tile['tile'],original_N_start=tile['original_N_start'],original_K_start=tile['original_K_start'],
                exact_original_represented_weight_FP64=exact,BF16_rounded_weight_FP64=rounded,
                original_reference_RMS=rms,nearest_BF16_max_error_over_reference_RMS=floor,
                unchanged_max_error_limit=.1,BF16_representation_floor_passed=floor<=.1))
    return dict(completed=True,CPU_only=True,CUDA_imports=0,Torch_imports=0,original_range_bytes_independently_rechecked=9216,
        source_sha256={str(p):sha(p.read_bytes()) for p in [manifest_path,Path(__file__),Path(__file__).parents[1]/'representation.py']},
        numerical_reference_scope='FP64 math.fsum on exact represented BF16 activation and original signedINT4/BF16scales. Separate BF16-rounded-dequant reference is diagnostic, not a tolerance or precision waiver.',
        tiles=rows,GPU_numerical_qualified=False,promoted=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=audit(a.input);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps([dict(tile=r['tile'],RMS=r['original_reference_RMS'],floor=r['nearest_BF16_max_error_over_reference_RMS'],passed=r['BF16_representation_floor_passed']) for r in result['tiles']],indent=2))
