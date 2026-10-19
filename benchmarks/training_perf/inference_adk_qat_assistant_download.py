"""Fetch the public assistant at one immutable revision; keep the QAT target intact."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import urllib.request

HERE = Path(__file__).resolve().parents[1]/'inference_records/performance/e2b_qat_20261017/preparation/gemma4_mtp_assistant_v237'
MODEL = 'google/gemma-4-E2B-it-assistant'
REVISION = '2d874ef7d29f9a30599a1e4b3c1cbc9595f005df'
TARGET = Path('/alex/gemma_swe_artifacts/models/gemma-4-e2b-it-assistant-bf16-v237')
ORIGINAL = Path('/alex/gemma_swe_artifacts/models/gemma-4-e2b-it-qat-w4a16-ct')
CONFIG_SHA = 'd1b2018bd9bd9459ce40b2998c0e32ab7df693053520cfbcdcf47a93cd4410d7'
FILES = ('README.md', 'config.json', 'generation_config.json', 'model.safetensors',
    'tokenizer.json', 'tokenizer_config.json')


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    assert sha(ORIGINAL/'config.json') == CONFIG_SHA
    TARGET.mkdir(exist_ok=False)
    records = []
    try:
        api = f'https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true'
        with urllib.request.urlopen(api, timeout=25) as response:
            metadata = json.load(response)
        assert metadata['sha'] == REVISION and metadata.get('gated') is False
        files = {row['rfilename']: row for row in metadata['siblings']}
        assert sum(files[name]['size'] for name in FILES) < 200_000_000
        for name in FILES:
            info = files[name]
            source = f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}'
            partial = TARGET/(name+'.partial')
            size = 0
            digest = hashlib.sha256()
            git = hashlib.sha1(('blob '+str(info['size'])+'\0').encode())
            with urllib.request.urlopen(source, timeout=45) as response, partial.open('xb') as stream:
                while chunk := response.read(1024**2):
                    size += len(chunk)
                    assert size <= info['size']
                    digest.update(chunk)
                    git.update(chunk)
                    stream.write(chunk)
            assert size == info['size'] and sha(partial) == digest.hexdigest()
            if info.get('lfs'):
                assert digest.hexdigest() == info['lfs']['sha256']
            else:
                assert git.hexdigest() == info['blobId']
            target = TARGET/name
            partial.rename(target)
            records.append(dict(name=name, bytes=size, sha256=digest.hexdigest(), source=source,
                upstream_LFS=info.get('lfs'), upstream_git_blob=info['blobId']))
            write(args.output/(name.replace('.', '_')+'_receipt.json'), records[-1])

        draft = json.loads((TARGET/'config.json').read_text())
        original = json.loads((ORIGINAL/'config.json').read_text())['text_config']
        text = draft['text_config']
        assert draft['model_type'] == 'gemma4_assistant' and draft['dtype'] == 'bfloat16'
        assert draft['backbone_hidden_size'] == original['hidden_size']
        shared_fields = ('vocab_size', 'num_key_value_heads', 'head_dim', 'global_head_dim', 'sliding_window')
        assert all(text[key] == original[key] for key in shared_fields)
        a, b = [json.loads((directory/'tokenizer.json').read_text()) for directory in (TARGET, ORIGINAL)]
        assert a['model']['vocab'] == b['model']['vocab']
        added = lambda value: {row['id']: row['content'] for row in value['added_tokens']}
        assert added(a) == added(b)
        with (TARGET/'model.safetensors').open('rb') as stream:
            header = json.loads(stream.read(struct.unpack('<Q', stream.read(8))[0]))
        result = dict(completed=True, model=MODEL, revision=REVISION, directory=str(TARGET), files=records,
            bytes=sum(row['bytes'] for row in records), target_config_sha256=CONFIG_SHA,
            compatibility=dict(backbone_hidden_size=draft['backbone_hidden_size'],
                shared_fields={key: text[key] for key in shared_fields}, vocabulary_ID_mapping_exact=True,
                added_token_ID_mapping_exact=True, draft_layers=text['num_hidden_layers'],
                draft_hidden_size=text['hidden_size'],
                tokenizer_components_equal={key: a.get(key) == b.get(key) for key in
                    ('normalizer', 'pre_tokenizer', 'post_processor', 'decoder')}),
            tensor_dtype_counts=dict(Counter(row['dtype'] for name, row in header.items() if name != '__metadata__')),
            scope='Public immutable assistant files verified against upstream Git/LFS hashes and read back. '
                'Only this new directory is written. Original QAT checkpoint/tokenizer stay intact. '
                'Static shape/vocabulary compatibility is not native-runtime, output, quality, speed or MFU qualification.')
        write(args.output/'completion.json', result)
        write(HERE/'download_receipt.json', result)
        print(json.dumps(dict(completed=True, bytes=result['bytes'], compatibility=result['compatibility']), indent=2))
    except BaseException as error:
        write(args.output/'failure.json', dict(completed=False, exception_type=type(error).__name__,
            HTTP_status=getattr(error, 'code', None), verified_files=records,
            partial_directory=str(TARGET), scope='Preserve all partial bytes; no retry or cleanup.'))
        raise
