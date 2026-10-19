"""Fetch one public immutable QAT candidate; no GPU or serving changes."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import signal
import struct
import time
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
MODEL=Path('/home/kd/Desktop/proj/gemma_swe/models/gemma-4-31b-it-qat-w4a16-ct')


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def save(path,value):
    data=json.dumps(value,indent=2)+'\n'
    with path.open('x') as stream:stream.write(data)


def ids(tokenizer):
    result=dict(tokenizer['model']['vocab']); result.update({r['content']:r['id'] for r in tokenizer['added_tokens']})
    return result


def run():
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));resource.setrlimit(resource.RLIMIT_CPU,(180,180))
    def expired(*args):raise TimeoutError('Preserve partial immutable download at240s bound')
    signal.signal(signal.SIGALRM,expired);signal.alarm(240)
    start=time.monotonic();planpath=HERE/'MTP_QAT_assistant_download_plan_v1.json';plan=json.loads(planpath.read_text())
    assert plan['public'] and plan['gated'] is False and plan['total_bytes']<1_100_000_000
    target=Path(plan['only_new_directory']);assert target.is_relative_to('/alex/gemma_swe_artifacts')
    target.mkdir(exist_ok=False)
    original_config_sha=sha(MODEL/'config.json');original_weight_metadata=((MODEL/'model.safetensors').stat().st_size,(MODEL/'model.safetensors').stat().st_mtime_ns)
    verified=[]
    try:
        for name,info in plan['files'].items():
            source=f'https://huggingface.co/{plan["model"]}/resolve/{plan["revision"]}/{name}'
            path=target/(name+'.partial');digest=hashlib.sha256();git=hashlib.sha1(('blob '+str(info['size'])+'\0').encode());size=0
            with urlopen(source,timeout=45) as response,path.open('xb') as stream:
                while chunk:=response.read(4*1024**2):
                    size+=len(chunk);assert size<=info['size'];digest.update(chunk);git.update(chunk);stream.write(chunk)
            assert size==info['size'] and sha(path)==digest.hexdigest()
            if info.get('lfs'):assert digest.hexdigest()==info['lfs']['sha256']
            else:assert git.hexdigest()==info['blobId']
            path.rename(target/name);verified.append(dict(name=name,bytes=size,sha256=digest.hexdigest(),source=source,
                upstream_LFS=info.get('lfs'),upstream_git_blob=info['blobId']))
            save(target/(name.replace('.','_')+'_receipt.json'),verified[-1])
        meta=json.loads((HERE/'MTP_QAT_assistant_metadata_CPU_v1.json').read_text());assert sha(target/'config.json')==meta['config_sha256']
        original=json.loads((MODEL/'config.json').read_text())['text_config'];draft=json.loads((target/'config.json').read_text());text=draft['text_config']
        assert draft['model_type']=='gemma4_assistant' and draft['dtype']=='bfloat16' and draft['backbone_hidden_size']==original['hidden_size']
        fields=('vocab_size','head_dim','global_head_dim','num_key_value_heads','num_global_key_value_heads','sliding_window')
        assert all(text[k]==original[k] for k in fields)
        a,b=[json.loads((p/'tokenizer.json').read_text()) for p in (target,MODEL)]
        assert a['model']['vocab']==b['model']['vocab'] and ids(a)==ids(b)
        assert sha(MODEL/'config.json')==original_config_sha
        assert ((MODEL/'model.safetensors').stat().st_size,(MODEL/'model.safetensors').stat().st_mtime_ns)==original_weight_metadata
        with (target/'model.safetensors').open('rb') as stream:
            length=struct.unpack('<Q',stream.read(8))[0];assert length<16*2**20;header=json.loads(stream.read(length))
        result=dict(completed=True,CPU_only=True,GPU_devices=0,model_startups=0,model=plan['model'],revision=plan['revision'],
            directory=str(target),verified_files=verified,bytes=sum(r['bytes'] for r in verified),wall_seconds=time.monotonic()-start,
            original_config_sha256=original_config_sha,original_weight_metadata=original_weight_metadata,
            config_sha256=sha(target/'config.json'),effective_token_ID_mapping_exact=True,
            raw_added_token_annotations_identical=a['added_tokens']==b['added_tokens'],
            tokenizer_components_equal={k:a.get(k)==b.get(k) for k in ('normalizer','pre_tokenizer','post_processor','decoder')},
            compatible_metadata={k:text[k] for k in fields},backbone_hidden_size=draft['backbone_hidden_size'],assistant_hidden_size=text['hidden_size'],
            tensor_dtype_counts=dict(Counter(r['dtype'] for n,r in header.items() if n!='__metadata__')),
            tensor_shapes={n:r['shape'] for n,r in header.items() if n!='__metadata__' and any(k in n for k in ('embed_tokens','lm_head','pre_projection','post_projection'))},
            source_sha256=sha(Path(__file__)),plan_sha256=sha(planpath),QAT_pairing_GPU_quality_qualified=False,
            scope='Verified public QAT candidate snapshot and exact target vocabulary/effective IDs. Original target bytes are unchanged. '
                  'Unquantized QAT assistant BF16 storage does not establish its precision pairing or native runtime compatibility '
                  'with the compressed-tensors W4A16 target. No GPU initialization, numerical/public/task-quality, throughput or MFU claim.')
        save(HERE/'MTP_QAT_assistant_download_receipt_v1.json',result)
        print(json.dumps({k:result[k] for k in ('completed','bytes','wall_seconds','effective_token_ID_mapping_exact','tensor_dtype_counts','tensor_shapes')}))
    except BaseException as error:
        save(HERE/'MTP_QAT_assistant_download_failure_v1.json',dict(completed=False,error=type(error).__name__+': '+str(error),
            HTTP_status=getattr(error,'code',None),verified_files=verified,directory=str(target),source_sha256=sha(Path(__file__))))
        raise
    finally:signal.alarm(0)


if __name__=='__main__':run()
