"""One read-only pass against the immutable official LFS weight identity."""
import hashlib
import json
from pathlib import Path
import struct
import time

from prepare_partition import HERE,sha,save


def check():
    spec=json.loads((HERE/'singleton_fit_spec_v2.json').read_text());file=Path(spec['model'])/'model.safetensors';before=file.stat()
    with file.open('rb') as stream:
        length=struct.unpack('<Q',stream.read(8))[0];header=json.loads(stream.read(length))
    keys=('model.language_model.embed_tokens.weight','lm_head.weight');regions={}
    for key in keys:
        tensor=header[key];assert tensor['dtype']=='BF16' and tensor['shape']==[262144,5376]
        a,b=tensor['data_offsets'];regions[key]=(8+length+a,8+length+b)
    complete=hashlib.sha256();tensors={key:hashlib.sha256() for key in keys};offset=0;began=time.monotonic()
    with file.open('rb') as stream:
        while block:=stream.read(4*1024**2):
            complete.update(block);end=offset+len(block)
            for key,(a,b) in regions.items():
                left,right=max(a,offset),min(b,end)
                if left<right:tensors[key].update(memoryview(block)[left-offset:right-offset])
            offset=end
    after=file.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    expected='1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20';digest=complete.hexdigest();tensor_hashes={k:v.hexdigest() for k,v in tensors.items()}
    result=dict(completed=True,read_only=True,GPU_devices=0,model_startups=0,CPU_threads=1,stream_buffer_bytes=4*1024**2,wall_seconds=time.monotonic()-began,
        model_file=str(file),bytes_read=offset,mtime_ns=after.st_mtime_ns,sha256=digest,expected_sha256=expected,expected_bytes=23265352448,
        official_weight_identity_matches=digest==expected and offset==23265352448,
        official_source=dict(repository='google/gemma-4-31B-it-qat-w4a16-ct',commit='ca9d5250d08695be35f2d632b434938b6d4aecfe',
            pointer='https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct/raw/ca9d5250d08695be35f2d632b434938b6d4aecfe/model.safetensors',
            file_page='https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct/blob/main/model.safetensors'),
        BF16_head_and_embedding_sha256=tensor_hashes,checkpoint_head_and_embedding_bytes_identical=len(set(tensor_hashes.values()))==1,
        scope='Complete current checkpoint byte identity, not only metadata. This is one sequential integrity read on the root/model disk, not a stress/throughput benchmark. It does not establish historical disk contents or a cause of the separate SSD link failures, nor explain floating-point/answer variation.',
        source_sha256={str(Path(__file__).resolve()):sha(Path(__file__).resolve())})
    save(HERE/'checkpoint_official_integrity_CPU_v1.json',result);print(json.dumps({k:result[k] for k in ('completed','official_weight_identity_matches','sha256','bytes_read','wall_seconds','checkpoint_head_and_embedding_bytes_identical')}))
    assert result['official_weight_identity_matches'],'Current weight bytes differ from the official immutable identity; stop further model trials'


if __name__=='__main__':check()
