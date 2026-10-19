"""Audit effective token IDs after the retained redundant-video-annotation mismatch."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

from inference_adk_qat_assistant_download import CONFIG_SHA, FILES, HERE, MODEL, ORIGINAL, REVISION, TARGET, sha, write


def token_ids(tokenizer):
    result = dict(tokenizer['model']['vocab'])
    result.update({row['content']: row['id'] for row in tokenizer['added_tokens']})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    base = HERE.parents[1]
    failure = json.loads((base/'runs_MTP_assistant_download_CPU_v238/worker/failure.json').read_text())
    assert failure['exception_type'] == 'AssertionError'
    files = failure['verified_files']
    assert [row['name'] for row in files] == list(FILES)
    assert all((TARGET/row['name']).stat().st_size == row['bytes'] and sha(TARGET/row['name']) == row['sha256'] for row in files)
    assert sha(ORIGINAL/'config.json') == CONFIG_SHA
    a, b = [json.loads((directory/'tokenizer.json').read_text()) for directory in (TARGET, ORIGINAL)]
    assert a['model']['vocab'] == b['model']['vocab'] and token_ids(a) == token_ids(b)
    aa, bb = [{row['id']: row for row in value['added_tokens']} for value in (a, b)]
    assert not aa.keys()-bb.keys() and bb.keys()-aa.keys() == {258884}
    assert all(aa[key] == bb[key] for key in aa)
    assert bb[258884]['content'] == '<|video|>' and bb[258884]['special']
    assert a['model']['vocab']['<|video|>'] == b['model']['vocab']['<|video|>'] == 258884
    draft = json.loads((TARGET/'config.json').read_text())
    original = json.loads((ORIGINAL/'config.json').read_text())['text_config']
    text = draft['text_config']
    assert draft['model_type'] == 'gemma4_assistant' and draft['dtype'] == 'bfloat16'
    assert draft['backbone_hidden_size'] == original['hidden_size']
    fields = ('vocab_size', 'num_key_value_heads', 'head_dim', 'global_head_dim', 'sliding_window')
    assert all(text[key] == original[key] for key in fields)
    with (TARGET/'model.safetensors').open('rb') as stream:
        header = json.loads(stream.read(struct.unpack('<Q', stream.read(8))[0]))
    result = dict(completed=True, static_text_MTP_compatible=True, model=MODEL, revision=REVISION,
        directory=str(TARGET), files=files, bytes=sum(row['bytes'] for row in files), target_config_sha256=CONFIG_SHA,
        compatibility=dict(base_vocabulary_exact=True, effective_vocabulary_ID_mapping_exact=True,
            added_annotation_tables_exact=False, redundant_target_only_annotation=bb[258884],
            backbone_hidden_size=draft['backbone_hidden_size'], shared_fields={key: text[key] for key in fields},
            draft_layers=text['num_hidden_layers'], draft_hidden_size=text['hidden_size'],
            tokenizer_components_equal={key: a.get(key) == b.get(key) for key in
                ('normalizer', 'pre_tokenizer', 'post_processor', 'decoder')}),
        tensor_dtype_counts=dict(Counter(row['dtype'] for name, row in header.items() if name != '__metadata__')),
        original_failed_download_gate_preserved=True,
        scope='A distinct semantic-ID audit after the retained annotation-equality failure. All six existing '
            'public payloads retain their verified immutable upstream hashes. Full base and merged token->ID '
            'maps are exact. Only the target additionally marks its already-existing video token as special. '
            'This is static compatibility for a language-only native MTP probe using original target token IDs '
            'and shared target embeddings; it does not claim all raw-text tokenization behavior is identical. '
            'No tokenizer/model files are changed or downloaded. No native loading, output, task-quality, '
            'speed, power/energy or MFU qualification.')
    write(args.output/'completion.json', result)
    write(HERE/'effective_token_ID_audit_v244.json', result)
    print(json.dumps(dict(completed=True, bytes=result['bytes'], compatibility=result['compatibility']), indent=2))
