import hashlib
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

import source_trace_viewer as viewer


class SourceViewerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.corpus = Path(self.temporary.name) / 'corpus'
        self.corpus.mkdir()
        thought = 'Inspect 🐍 before calling.'
        self.row = dict(source=dict(repo='example/repo', instance_id='issue-123', teacher='teacher',
            protocol_conversion_version='mini-bash-to-adk-v5'), axes=dict(family='api_contract'),
            messages=[dict(role='user', content='Fix the issue'),
                dict(role='assistant', content='', reasoning_content=thought,
                    reasoning_provenance=[dict(kind='published_reasoning', field='reasoning_content',
                        start=0, end=len(thought), mapped_sha256=hashlib.sha256(thought.encode()).hexdigest())],
                    tool_calls=[dict(function=dict(name='run_command', arguments=dict(command='ls')))]),
                dict(role='tool', content='recorded files'),
                dict(role='assistant', content='', tool_calls=[dict(function=dict(name='submit_patch'))])])
        splits = {}
        for split in ('train', 'validation'):
            raw = (json.dumps(self.row, ensure_ascii=False) + '\n').encode()
            (self.corpus / (split + '.jsonl')).write_bytes(raw)
            splits[split] = dict(tasks=1, sha256=hashlib.sha256(raw).hexdigest(),
                counts=dict(assistant_messages=2))
        (self.corpus / 'report.json').write_text(json.dumps(dict(
            protocol_conversion_version='mini-bash-to-adk-v5', splits=splits)))
        (self.corpus.parent / 'build-status.json').write_text(json.dumps(dict(state='GPU pending')))
        (self.corpus.parent / 'queue-status-v3.json').write_text(json.dumps(dict(state='queued')))

    def tearDown(self):
        self.temporary.cleanup()

    def test_decisions_preserve_reasoning_and_only_their_following_observations(self):
        items, report = viewer.source_index(self.corpus)
        self.assertEqual(len(items), 2)
        first = viewer.read_trace(self.corpus, items[0], 0)
        self.assertEqual(first['reasoning_spans'][0]['text'], 'Inspect 🐍 before calling.')
        self.assertEqual(first['observations'], [dict(role='tool', content='recorded files')])
        self.assertEqual(first['timeline'][1]['tools'], ['submit_patch'])
        last = viewer.read_trace(self.corpus, items[0], 1)
        self.assertEqual((last['observations'], last['reasoning_spans']), ([], []))
        with self.assertRaisesRegex(ValueError, 'outside'):
            viewer.read_trace(self.corpus, items[0], 2)

    def test_modified_corpus_is_rejected_at_indexing_and_after_indexing(self):
        items, _ = viewer.source_index(self.corpus)
        path = self.corpus / 'train.jsonl'
        path.write_bytes(path.read_bytes().replace(b'recorded files', b'changed! files'))
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            viewer.source_index(self.corpus)
        with self.assertRaisesRegex(ValueError, 'changed after indexing'):
            viewer.read_trace(self.corpus, items[0], 0)

    def test_http_sources_are_not_reported_as_final_windows(self):
        items, report = viewer.source_index(self.corpus)
        server = ThreadingHTTPServer(('127.0.0.1', 0), viewer.make_handler(self.corpus, items, report))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(base + '/api/status') as response:
                self.assertFalse(json.load(response)['final_windows_ready'])
            with urlopen(base + '/api/traces?split=validation&search=issue-123&sort=decisions_desc') as response:
                listing = json.load(response)
            self.assertEqual((listing['count'], listing['items'][0]['split']), (1, 'validation'))
            with urlopen(base + '/api/trace/1?decision=1') as response:
                self.assertEqual(json.load(response)['assistant']['tool_calls'][0]['function']['name'], 'submit_patch')
            for path, expected in [('/api/trace/999', 404), ('/api/traces?split=invalid', 400),
                                   ('/api/trace/0?decision=-1', 400)]:
                with self.assertRaises(HTTPError) as failure:
                    urlopen(base + path)
                self.assertEqual(failure.exception.code, expected)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == '__main__':
    unittest.main()
