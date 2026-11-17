"""Coalesce exact native prefixes, then pack isolated sequences into 32K batches.

All original assistant targets survive exactly once. Independent segments require
variable-length causal attention; ordinary attention over concatenated IDs is
incorrect. This format is separate from the live suffix-only trainer.
"""
from __future__ import annotations

import argparse
from array import array
from bisect import bisect_left, insort
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

FORMAT = 'adk-compaction-packed-v1'
CONTEXT = 32768


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+'\n')


def coalesce(rows):
    """Merge only complete token-prefix extensions within one actor context."""
    chain = []

    def segment():
        last = chain[-1][1]
        targets = [dict(window_index=i, start=r['loss_start'], end=r['token_count'],
                        kind=r['kind'], summary_number=r['summary_number'],
                        target_turn_index=r.get('target_turn_index'),
                        reasoning_tokens=r.get('reasoning_tokens', 0),
                        rendered_sha256=r['rendered_sha256'],
                        label_mask_sha256=r['label_mask_sha256']) for i, r in chain]
        return dict(input_ids=last['input_ids'], targets=targets,
                    token_count=last['token_count'],
                    target_tokens=sum(t['end']-t['start'] for t in targets),
                    source=last['source'], axes=last['axes'])

    for index, row in enumerate(rows):
        ids, start = row['input_ids'], row['loss_start']
        if (row['serialization_version'] != 'adk-compaction-native-v5'
            or row['history_messages_dropped'] != 0 or row['kind'] not in ('action', 'summary')
            or row['token_count'] != len(ids) or not 0 < start < len(ids) <= CONTEXT
            or row['target_tokens'] != len(ids)-start):
            raise ValueError('invalid admitted native window')
        if chain:
            previous = chain[-1][1]
            same_task = all(previous['source'][key] == row['source'][key]
                            for key in ('repo', 'instance_id'))
            extends = (same_task and row['kind'] == previous['kind'] == 'action'
                       and row['summary_number'] == previous['summary_number']
                       and previous['token_count'] <= start
                       and ids[:previous['token_count']] == previous['input_ids'])
            if not extends:
                yield segment()
                chain = []
        chain.append((index, row))
    if chain:
        yield segment()


def labels_for(segment):
    ids = segment['input_ids']
    labels, previous_end = [-100]*len(ids), 0
    for target in segment['targets']:
        start, end = target['start'], target['end']
        if not previous_end <= start < end <= len(ids) or start == 0:
            raise ValueError('invalid or overlapping target spans')
        labels[start:end] = ids[start:end]
        previous_end = end
    return labels


def best_fit(lengths, capacity=CONTEXT):
    """Best-fit decreasing without splitting, padding, or dropping a segment."""
    packs, available = [], []
    for index in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        length = lengths[index]
        if not 0 < length <= capacity:
            raise ValueError('segment exceeds packing capacity')
        location = bisect_left(available, (length, -1))
        if location == len(available):
            pack = len(packs)
            packs.append([])
            remaining = capacity
        else:
            remaining, pack = available.pop(location)
        packs[pack].append(index)
        if remaining > length:
            insort(available, (remaining-length, pack))
    return packs


class PackedDataset:
    """Read only the requested batch; do not materialize the corpus as Python IDs.

    ``torch_inputs`` provides reset positions and explicit cumulative lengths.
    Its consumer must implement varlen causal attention for BOTH full and sliding
    layers and preserve Gemma's shared KV behavior. Data verification alone does
    not qualify a patched Unsloth attention backend.
    """
    def __init__(self, root, split):
        self.root = Path(root)
        manifest = json.loads((self.root/'manifest.json').read_text())
        if manifest['format'] != FORMAT:
            raise ValueError('unsupported packed dataset format')
        directory = self.root/split
        self.segments = [json.loads(line) for line in (directory/'segments.jsonl').open()]
        self.packs = [json.loads(line) for line in (directory/'packs.jsonl').open()]
        self.tokens = (directory/'tokens.u32').open('rb')

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.tokens.close()

    def __len__(self):
        return len(self.packs)

    def segment(self, index):
        metadata = self.segments[index]
        self.tokens.seek(metadata['offset']*4)
        data = self.tokens.read(metadata['token_count']*4)
        if len(data) != metadata['token_count']*4:
            raise ValueError('truncated packed token store')
        ids = array('I')
        ids.frombytes(data)
        if sys.byteorder != 'little':
            ids.byteswap()
        return dict(metadata, input_ids=ids.tolist())

    def __getitem__(self, index):
        ids, labels, positions, cumulative = [], [], [], [0]
        for segment_id in self.packs[index]['segments']:
            segment = self.segment(segment_id)
            ids.extend(segment['input_ids'])
            labels.extend(labels_for(segment))
            positions.extend(range(segment['token_count']))
            cumulative.append(len(ids))
        return dict(input_ids=ids, labels=labels, position_ids=positions,
                    cu_seq_lens=cumulative, max_seqlen=max(b-a for a, b in zip(cumulative, cumulative[1:])),
                    target_tokens=self.packs[index]['target_tokens'])

    def torch_inputs(self, index, device='cpu'):
        import torch
        batch = self[index]
        cumulative = torch.tensor(batch['cu_seq_lens'], dtype=torch.int32, device=device)
        return dict(input_ids=torch.tensor([batch['input_ids']], device=device),
                    labels=torch.tensor([batch['labels']], device=device),
                    position_ids=torch.tensor([batch['position_ids']], device=device),
                    attention_mask=None, cu_seq_lens_q=cumulative, cu_seq_lens_k=cumulative,
                    max_length_q=batch['max_seqlen'], max_length_k=batch['max_seqlen'], use_cache=False)


def _build_split(source, output, split, inputs):
    directory = output/split
    directory.mkdir()
    metadata, tasks, repos, counts = [], set(), set(), Counter()
    with (directory/'tokens.u32').open('wb') as token_file, (directory/'segments.jsonl').open('w') as records:
        for number, (relative, expected) in enumerate(sorted(inputs.items()), 1):
            path = source/relative
            if sha(path) != expected:
                raise ValueError('admitted input hash changed: '+relative)
            with gzip.open(path, 'rt') as stream:
                rows = [json.loads(line) for line in stream]
            for row in rows:
                tasks.add((row['source']['repo'].casefold(), row['source']['instance_id'].casefold()))
                repos.add(row['source']['repo'].casefold().removesuffix('.git').strip('/'))
                counts['original_windows'] += 1
                counts['original_tokens'] += row['token_count']
                counts['target_tokens'] += row['target_tokens']
                counts['kind:'+row['kind']] += 1
            for segment in coalesce(rows):
                ids = array('I', segment.pop('input_ids'))
                if ids.itemsize != 4:
                    raise ValueError('requires four-byte unsigned token storage')
                if sys.byteorder != 'little':
                    ids.byteswap()
                segment.update(offset=token_file.tell()//4, source_file=relative)
                token_file.write(ids.tobytes())
                records.write(json.dumps(segment, separators=(',', ':'))+'\n')
                metadata.append(segment)
            if number % 256 == 0:
                print(json.dumps(dict(split=split, episodes=number, phase='coalescing')), flush=True)
    packs = best_fit([s['token_count'] for s in metadata])
    with (directory/'packs.jsonl').open('w') as stream:
        for indexes in packs:
            stream.write(json.dumps(dict(segments=indexes,
                token_count=sum(metadata[i]['token_count'] for i in indexes),
                target_tokens=sum(metadata[i]['target_tokens'] for i in indexes)))+'\n')
    processed = sum(s['token_count'] for s in metadata)
    counts.update(tasks=len(tasks), segments=len(metadata), packs=len(packs), processed_tokens=processed,
                  fixed_32k_slot_tokens=len(packs)*CONTEXT, padding_tokens=len(packs)*CONTEXT-processed,
                  minimum_packs_by_token_count=math.ceil(processed/CONTEXT))
    result = dict(counts, occupancy=processed/(len(packs)*CONTEXT),
                  token_reduction_percent=100*(1-processed/counts['original_tokens']))
    return result, tasks, repos


def build_dataset(source, output):
    source, output = Path(source), Path(output)
    admission = json.loads((source/'training-admission.json').read_text())
    if admission['status'] != 'passed' or admission.get('screen') is not False:
        raise ValueError('requires the full qualified native dataset')
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    manifest = dict(format=FORMAT, status='building', source=str(source.resolve()), max_tokens=CONTEXT,
                    source_admission_sha256=sha(source/'training-admission.json'),
                    builder_sha256=sha(__file__), token_dtype='uint32-little-endian', cohorts={},
                    consumer_contract='varlen causal block-diagonal attention; reset positions per segment; multi-span assistant-only loss',
                    gpu_qualified=False, training_quality_qualified=False)
    dump(output/'manifest.json', manifest)
    try:
        identities = []
        for split in ('train', 'validation'):
            cohort, tasks, repos = _build_split(source, output, split, admission['input_sha256'][split])
            manifest['cohorts'][split] = cohort
            identities.append((tasks, repos))
        if any(identities[0][i] & identities[1][i] for i in range(2)):
            raise ValueError('train/validation task or repository overlap')
        manifest['file_sha256'] = {str(p.relative_to(output)): sha(p) for p in sorted(output.glob('*/*'))}
        manifest['status'] = 'built'
        dump(output/'manifest.json', manifest)
        manifest['verification'] = verify_dataset(output, source)
        manifest.update(status='cpu_verified', elapsed_seconds=time.monotonic()-started)
        dump(output/'manifest.json', manifest)
        return manifest
    except BaseException as error:
        manifest.update(status='failed', error=type(error).__name__+': '+str(error))
        dump(output/'manifest.json', manifest)
        raise


def verify_dataset(output, source):
    """Independently reopen source and packed bytes; verify every original view."""
    output, source = Path(output), Path(source)
    manifest = json.loads((output/'manifest.json').read_text())
    if sha(source/'training-admission.json') != manifest['source_admission_sha256']:
        raise ValueError('source admission hash changed')
    for relative, expected in manifest['file_sha256'].items():
        if sha(output/relative) != expected:
            raise ValueError('packed file hash changed: '+relative)
    admission = json.loads((source/'training-admission.json').read_text())
    checked = 0
    for split in ('train', 'validation'):
        with PackedDataset(output, split) as data:
            flattened = [i for pack in data.packs for i in pack['segments']]
            if sorted(flattened) != list(range(len(data.segments))):
                raise ValueError('packed segment coverage changed')
            for pack in data.packs:
                total = sum(data.segments[i]['token_count'] for i in pack['segments'])
                targets = sum(data.segments[i]['target_tokens'] for i in pack['segments'])
                if not 0 < total <= CONTEXT or total != pack['token_count'] or targets != pack['target_tokens']:
                    raise ValueError('invalid pack totals')
            lookup = {}
            for i, segment in enumerate(data.segments):
                for target in segment['targets']:
                    key = segment['source_file'], target['window_index']
                    if key in lookup:
                        raise ValueError('original target duplicated')
                    lookup[key] = i, target
            windows = tokens = targets = 0
            for relative, expected in sorted(admission['input_sha256'][split].items()):
                if sha(source/relative) != expected:
                    raise ValueError('admitted input hash changed: '+relative)
                cached = {}
                with gzip.open(source/relative, 'rt') as stream:
                    for index, line in enumerate(stream):
                        row = json.loads(line)
                        group, target = lookup.pop((relative, index))
                        if group not in cached:
                            cached[group] = data.segment(group)
                            labels = labels_for(cached[group])
                            if sum(label != -100 for label in labels) != cached[group]['target_tokens']:
                                raise ValueError('packed mask count changed')
                        ids = cached[group]['input_ids']
                        if (ids[:row['token_count']] != row['input_ids']
                            or target['start'] != row['loss_start'] or target['end'] != row['token_count']
                            or target['kind'] != row['kind'] or target['summary_number'] != row['summary_number']
                            or target['label_mask_sha256'] != row['label_mask_sha256']):
                            raise ValueError('original context or target changed')
                        windows += 1
                        tokens += row['token_count']
                        targets += row['target_tokens']
            expected = admission['cohorts'][split]
            if (lookup or windows != expected['windows'] or tokens != expected['input_tokens']
                or targets != expected['target_tokens']):
                raise ValueError('original cohort coverage changed')
            checked += windows
    return dict(status='passed', original_windows_verified=checked,
                checks=['all source and output byte hashes', 'every original context is an exact segment prefix',
                        'every original target supervised exactly once', 'tool and conditioning gaps masked',
                        'no segment split or duplicated between packs', 'every batch at most 32768 tokens'],
                scope='CPU data equivalence; model-specific GPU attention and training quality remain unqualified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['build', 'verify'])
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = (build_dataset(args.source, args.output) if args.operation == 'build'
              else verify_dataset(args.output, args.source))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
