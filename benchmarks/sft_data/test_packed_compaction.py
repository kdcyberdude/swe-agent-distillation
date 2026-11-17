"""Packing preserves the original causal tasks and every supervised token."""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from packed_compaction import PackedDataset, best_fit, build_dataset, coalesce, labels_for, verify_dataset


def row(ids, start, *, kind='action', summary=0, repo='outside/train'):
    return dict(input_ids=ids, loss_start=start, token_count=len(ids),
                target_tokens=len(ids)-start, kind=kind, summary_number=summary,
                target_turn_index=len(ids), serialization_version='adk-compaction-native-v5',
                history_messages_dropped=0, rendered_sha256='fixture', label_mask_sha256='fixture',
                source=dict(repo=repo, instance_id=repo+'-task', record_id=repo,
                            teacher='fixture'), axes=dict(family='general_repair'))


def fixture_source(root, *, overlapping=False):
    hashes, cohorts = {}, {}
    for split, rows in [
        ('train', [row([1, 2, 3], 2), row([1, 2, 3, 4, 5, 6], 5),
                   row([7, 8, 9, 10], 2, kind='summary'),
                   row([1, 11, 12], 2, summary=1)]),
        ('validation', [row([2, 4, 6, 8], 2, repo='outside/train' if overlapping else 'outside/validation')])]:
        path = root/'shard-0'/split/'trace.jsonl.gz'
        path.parent.mkdir(parents=True)
        with gzip.open(path, 'wt') as stream:
            for entry in rows:
                stream.write(json.dumps(entry)+'\n')
        hashes[split] = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()}
        cohorts[split] = dict(tasks=1, windows=len(rows),
                             input_tokens=sum(r['token_count'] for r in rows),
                             target_tokens=sum(r['target_tokens'] for r in rows))
    (root/'training-admission.json').write_text(json.dumps(
        dict(status='passed', screen=False, input_sha256=hashes, cohorts=cohorts)))
    return root


def test_maximal_merge_preserves_targets_and_stops_at_compaction_or_summary():
    rows = [row([1, 2, 3], 2), row([1, 2, 3, 4, 5, 6], 5),
            row([7, 8, 9], 2, kind='summary'), row([1, 2, 10], 2, summary=1)]
    groups = list(coalesce(rows))
    assert len(groups) == 3
    assert groups[0]['input_ids'] == [1, 2, 3, 4, 5, 6]
    assert labels_for(groups[0]) == [-100, -100, 3, -100, -100, 6]
    assert sum(g['target_tokens'] for g in groups) == sum(r['target_tokens'] for r in rows)
    assert [t['window_index'] for g in groups for t in g['targets']] == list(range(4))


def test_only_exact_prefixes_can_share_computation():
    rows = [row([1, 2, 3], 2), row([1, 9, 3, 4, 5], 4),
            row([1, 9, 3, 4, 5, 6, 7], 6, summary=1)]
    assert len(list(coalesce(rows))) == 3


def test_best_fit_keeps_every_segment_whole_and_reaches_known_lower_bound():
    lengths = [12, 12, 8, 8, 8]
    packs = best_fit(lengths, 24)
    assert len(packs) == 2
    assert sorted(i for pack in packs for i in pack) == list(range(5))
    assert all(sum(lengths[i] for i in pack) == 24 for pack in packs)
    with pytest.raises(ValueError, match='capacity'):
        best_fit([25], 24)


def test_build_and_reader_preserve_spans_and_reset_positions(tmp_path):
    source = fixture_source(tmp_path/'source')
    output = tmp_path/'packed'
    report = build_dataset(source, output)
    assert report['status'] == 'cpu_verified'
    assert report['cohorts']['train']['original_tokens'] == 16
    assert report['cohorts']['train']['processed_tokens'] == 13
    assert report['cohorts']['train']['target_tokens'] == 5
    with PackedDataset(output, 'train') as data:
        batch = data[0]
        assert batch['cu_seq_lens'] == [0, 6, 10, 13]
        assert batch['position_ids'] == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 0, 1, 2]
        assert batch['labels'] == [-100, -100, 3, -100, -100, 6,
                                   -100, -100, 9, 10, -100, -100, 12]
        assert batch['target_tokens'] == 5
        assert all(batch['labels'][i] == -100 for i in batch['cu_seq_lens'][:-1])
    assert verify_dataset(output, source)['original_windows_verified'] == 5


def test_builder_refuses_changed_admitted_inputs_and_split_overlap(tmp_path):
    source = fixture_source(tmp_path/'source')
    path = next(source.glob('shard-*/train/*.gz'))
    with path.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='hash'):
        build_dataset(source, tmp_path/'changed')
    overlap = fixture_source(tmp_path/'overlap', overlapping=True)
    with pytest.raises(ValueError, match='overlap'):
        build_dataset(overlap, tmp_path/'bad-split')


def test_independent_verification_detects_corrupt_token_store(tmp_path):
    source = fixture_source(tmp_path/'source')
    output = tmp_path/'packed'
    build_dataset(source, output)
    with (output/'train/tokens.u32').open('r+b') as stream:
        stream.write(b'\x00\x00\x00\x00')
    with pytest.raises(ValueError, match='hash'):
        verify_dataset(output, source)


def test_packed_loss_and_all_gradients_match_originals_with_isolated_attention():
    import torch
    import torch.nn.functional as F

    class CausalModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(32, 8)
            self.position = torch.nn.Embedding(32, 8)
            self.qkv = torch.nn.Linear(8, 24)
            self.head = torch.nn.Linear(8, 32)

        def forward(self, ids, boundaries):
            positions = torch.cat([torch.arange(b-a) for a, b in zip(boundaries, boundaries[1:])])
            x = self.embed(torch.tensor(ids))+self.position(positions)
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            allowed = torch.zeros(len(ids), len(ids), dtype=torch.bool)
            for a, b in zip(boundaries, boundaries[1:]):
                allowed[a:b, a:b] = torch.ones(b-a, b-a, dtype=torch.bool).tril()
            attention = (q@k.T/8**.5).masked_fill(~allowed, -torch.inf).softmax(-1)
            return self.head(x+attention@v)

    torch.manual_seed(9)
    separate = CausalModel().double()
    packed = deepcopy(separate)
    rows = [row([1, 2, 3], 2), row([1, 2, 3, 4, 5, 6], 5), row([7, 8, 9, 10], 2)]
    reference = 0.
    for entry in rows:
        logits = separate(entry['input_ids'], [0, entry['token_count']])
        labels = torch.tensor([-100]*entry['loss_start']+entry['input_ids'][entry['loss_start']:])
        reference = reference+F.cross_entropy(logits[:-1], labels[1:], ignore_index=-100, reduction='sum')
    reference = reference/4
    reference.backward()
    groups = list(coalesce(rows))
    ids = [i for group in groups for i in group['input_ids']]
    labels = [i for group in groups for i in labels_for(group)]
    boundaries = [0, 6, 10]
    logits = packed(ids, boundaries)
    actual = F.cross_entropy(logits[:-1], torch.tensor(labels[1:]), ignore_index=-100, reduction='sum')/4
    actual.backward()
    torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
    for a, b in zip(separate.parameters(), packed.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-12, rtol=1e-12)
    changed = [31]*6+ids[6:]
    torch.testing.assert_close(packed(changed, boundaries)[6:], logits[6:], atol=0, rtol=0)


def test_native_gemma_shared_kv_packed_payload_matches_separate_examples(tmp_path):
    import torch
    from transformers import Gemma4TextConfig, Gemma4ForCausalLM

    source = fixture_source(tmp_path/'source')
    output = tmp_path/'packed'
    build_dataset(source, output)
    config = Gemma4TextConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, global_head_dim=8, num_global_key_value_heads=1, num_kv_shared_layers=2,
        hidden_size_per_layer_input=4, vocab_size_per_layer_input=32,
        layer_types=['sliding_attention', 'full_attention']*2, sliding_window=4,
        max_position_embeddings=64, attention_k_eq_v=True, use_double_wide_mlp=True,
        rope_parameters={kind:dict(rope_type='default', rope_theta=10000.)
                         for kind in ['sliding_attention', 'full_attention']}, use_cache=False)
    config._attn_implementation = 'eager'
    torch.manual_seed(11)
    separate = Gemma4ForCausalLM(config).eval()
    packed = deepcopy(separate)
    assert sum(layer.self_attn.is_kv_shared_layer for layer in separate.model.layers) == 2
    with gzip.open(next(source.glob('shard-*/train/*.gz')), 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    expected = 0.
    for entry in rows:
        labels = [-100]*entry['loss_start']+entry['input_ids'][entry['loss_start']:]
        expected = expected+separate(input_ids=torch.tensor([entry['input_ids']]),
            labels=torch.tensor([labels]), use_cache=False).loss*entry['target_tokens']/5
    expected.backward()
    with PackedDataset(output, 'train') as data:
        payload = data.torch_inputs(0)
    assert payload['attention_mask'] is None
    assert payload['cu_seq_lens_q'].dtype == torch.int32
    actual = packed(**payload).loss
    actual.backward()
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    for a, b in zip(separate.parameters(), packed.parameters()):
        if a.grad is not None or b.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=2e-5)
    baseline = packed(**{k:v for k,v in payload.items() if k != 'labels'}).logits
    changed = dict(payload)
    changed.pop('labels')
    changed['input_ids'] = payload['input_ids'].clone()
    changed['input_ids'][:, :6] = 31
    torch.testing.assert_close(packed(**changed).logits[:, 6:], baseline[:, 6:], atol=0, rtol=0)
