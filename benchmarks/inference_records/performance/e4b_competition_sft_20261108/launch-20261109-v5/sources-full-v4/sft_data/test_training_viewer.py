import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import urlopen

import training_viewer as viewer


class FakeTokenizer:
    def decode(self, ids, **kwargs):
        return ''.join(chr(96 + item) for item in ids)

    def __call__(self, text, **kwargs):
        return {'input_ids': [ord(char) - 96 for char in text]}

    def convert_ids_to_tokens(self, ids):
        return [chr(96 + item) for item in ids]


def row(ids, start, kind='action'):
    labels = [-100] * start + ids[start:]
    return dict(input_ids=ids, loss_start=start, token_count=len(ids), target_tokens=len(ids)-start,
        label_mask_sha256=hashlib.sha256(json.dumps(labels, sort_keys=True, ensure_ascii=False,
            separators=(',', ':')).encode()).hexdigest(),
        rendered_sha256=hashlib.sha256(FakeTokenizer().decode(ids).encode()).hexdigest(),
        kind=kind, summary_number=0, source=dict(repo='project/repo', instance_id='issue-123',
        dataset_id='example', teacher='teacher'), axes=dict(family='routing'))


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = self.root / 'data'
        self.manifest = self.root / 'manifest.json'
        self.index = self.root / 'index.sqlite3'
        inputs, cohorts = {}, {}
        for split in ('train', 'validation'):
            directory = self.data / 'shard-0' / split
            directory.mkdir(parents=True)
            path = directory / 'episode.jsonl.gz'
            records = [row([1, 2, 3], 2), row([4, 5, 6, 7], 1, 'summary')]
            with gzip.open(path, 'wt', encoding='utf-8') as stream:
                for record in records:
                    stream.write(json.dumps(record) + '\n')
            inputs[split] = {str(path.relative_to(self.data)): viewer.sha256(path)}
            cohorts[split] = {'windows': len(records)}
        self.manifest.write_text(json.dumps({'input_sha256': inputs, 'cohorts': cohorts}))

    def tearDown(self):
        self.temporary.cleanup()

    def test_roundtrip_and_boundary_follow_actual_mask(self):
        result = viewer.display_row(row([1, 2, 3, 4], 2), FakeTokenizer())
        self.assertEqual((result['context'], result['target']), ('ab', 'cd'))
        self.assertTrue(result['roundtrip_exact'])
        corrupt = row([1, 2, 3], 2)
        corrupt['label_mask_sha256'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'mask hash'):
            viewer.display_row(corrupt, FakeTokenizer())

    def test_indexes_only_pinned_windows_and_refuses_changed_source(self):
        viewer.build_index(self.data, self.manifest, self.index)
        with viewer.sqlite3.connect(self.index) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM windows').fetchone()[0], 4)
        self.index.unlink()
        path = next(self.data.glob('shard-0/train/*.gz'))
        path.write_bytes(path.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            viewer.build_index(self.data, self.manifest, self.index)
        self.assertFalse(self.index.exists())

    def test_search_and_second_window_return_real_tokens(self):
        viewer.build_index(self.data, self.manifest, self.index)
        server = ThreadingHTTPServer(('127.0.0.1', 0), viewer.make_handler(self.data, self.index, FakeTokenizer()))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(base + '/api/windows?split=train&kind=summary&search=issue-123') as response:
                listing = json.load(response)
            self.assertEqual(listing['count'], 1)
            with urlopen(base + '/api/window/' + str(listing['items'][0]['id'])) as response:
                example = json.load(response)
            self.assertEqual((example['context'], example['target'], example['ids']), ('d', 'efg', [4, 5, 6, 7]))
            with urlopen(base + '/api/windows?split=train&sort=tokens_desc') as response:
                descending = json.load(response)['items']
            with urlopen(base + '/api/windows?split=train&sort=tokens_asc') as response:
                ascending = json.load(response)['items']
            self.assertEqual([item['token_count'] for item in descending], [4, 3])
            self.assertEqual([item['token_count'] for item in ascending], [3, 4])
            with urlopen(base + '/api/trace/' + str(listing['items'][0]['id'])) as response:
                trace = json.load(response)
            self.assertEqual(trace['split'], 'train')
            self.assertEqual([item['kind'] for item in trace['items']], ['action', 'summary'])
            self.assertEqual([item['token_count'] for item in trace['items']], [3, 4])
            with self.assertRaises(HTTPError) as failure:
                urlopen(base + '/api/windows?sort=invalid')
            self.assertEqual(failure.exception.code, 400)
            with self.assertRaises(HTTPError) as failure:
                urlopen(base + '/api/trace/999')
            self.assertEqual(failure.exception.code, 404)
            with self.assertRaises(HTTPError) as failure:
                urlopen(base + '/api/window/999')
            self.assertEqual(failure.exception.code, 404)
        finally:
            server.shutdown(); server.server_close(); thread.join()


if __name__ == '__main__':
    unittest.main()
