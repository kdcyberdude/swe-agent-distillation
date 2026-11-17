"""Read-only inspection of restored v5 sources, before GPU compaction replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path('/alex/gemma_swe_artifacts/e4b_competition_sft_20261108')
HTML = Path(__file__).with_suffix('.html')


def source_index(corpus):
    report = json.loads((corpus / 'report.json').read_text())
    if report['protocol_conversion_version'] != 'mini-bash-to-adk-v5':
        raise ValueError('Expected restored reasoning-preserving v5 corpus')
    items = []
    for split in ('train', 'validation'):
        digest, count, decisions = hashlib.sha256(), 0, 0
        with (corpus / (split + '.jsonl')).open('rb') as stream:
            while True:
                offset = stream.tell()
                raw = stream.readline()
                if not raw:
                    break
                digest.update(raw)
                row = json.loads(raw)
                source, messages = row['source'], row['messages']
                if source['protocol_conversion_version'] != 'mini-bash-to-adk-v5':
                    raise ValueError('Mixed source conversion versions')
                actions = sum(m['role'] == 'assistant' for m in messages)
                items.append(dict(id=len(items), split=split, offset=offset, size=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(), repo=source['repo'],
                    instance=source['instance_id'], teacher=source['teacher'],
                    family=row['axes']['family'], decisions=actions,
                    characters=sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)))
                count += 1
                decisions += actions
        expected = report['splits'][split]
        if digest.hexdigest() != expected['sha256']:
            raise ValueError('Source corpus hash mismatch: ' + split)
        if count != expected['tasks'] or decisions != expected['counts']['assistant_messages']:
            raise ValueError('Source corpus count mismatch: ' + split)
    return items, report


def read_trace(corpus, item, decision):
    with (corpus / (item['split'] + '.jsonl')).open('rb') as stream:
        stream.seek(item['offset'])
        raw = stream.read(item['size'])
    if hashlib.sha256(raw).hexdigest() != item['sha256']:
        raise ValueError('Source trace changed after indexing')
    row = json.loads(raw)
    messages = row['messages']
    positions = [i for i, m in enumerate(messages) if m['role'] == 'assistant']
    if not 0 <= decision < len(positions):
        raise ValueError('Decision outside this trace')
    start = positions[decision]
    end = positions[decision + 1] if decision + 1 < len(positions) else len(messages)
    assistant = messages[start]
    reasoning = assistant.get('reasoning_content', '')
    spans = []
    for span in assistant.get('reasoning_provenance', []):
        text = reasoning[span['start']:span['end']]
        if hashlib.sha256(text.encode()).hexdigest() != span['mapped_sha256']:
            raise ValueError('Reasoning provenance hash mismatch')
        spans.append(dict(kind=span['kind'], field=span['field'], text=text))
    return dict(source=row['source'], axes=row['axes'], decision=decision,
        decision_count=len(positions), task=[m for m in messages if m['role'] == 'user'],
        assistant=assistant, reasoning_spans=spans, observations=messages[start + 1:end],
        timeline=[dict(decision=n, reasoning_characters=len(messages[i].get('reasoning_content', '')),
            kinds=[p['kind'] for p in messages[i].get('reasoning_provenance', [])],
            tools=[t['function']['name'] for t in messages[i].get('tool_calls', [])])
            for n, i in enumerate(positions)])


def make_handler(corpus, items, report):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            try:
                if parsed.path == '/':
                    body, mime = HTML.read_bytes(), 'text/html; charset=utf-8'
                else:
                    if parsed.path == '/api/status':
                        status = json.loads((corpus.parent / 'build-status.json').read_text())
                        queue = json.loads((corpus.parent / 'queue-status-v3.json').read_text())
                        result = dict(stage=status['state'], queue=queue['state'],
                            queue_reason=queue.get('reason'), final_windows_ready=False,
                            splits=report['splits'])
                    elif parsed.path == '/api/traces':
                        split = query.get('split', ['train'])[0]
                        search = query.get('search', [''])[0].casefold()
                        sort = query.get('sort', ['order'])[0]
                        offset = int(query.get('offset', ['0'])[0])
                        if split not in ('train', 'validation') or offset < 0:
                            raise ValueError('Invalid split or offset')
                        if sort not in ('order', 'decisions_desc', 'characters_desc'):
                            raise ValueError('Invalid sort')
                        selected = [i for i in items if i['split'] == split and search in
                            ' '.join(i[k] for k in ('repo', 'instance', 'family', 'teacher')).casefold()]
                        if sort != 'order':
                            selected.sort(key=lambda i: i[sort.removesuffix('_desc')], reverse=True)
                        result = dict(count=len(selected), items=[{k: i[k] for k in
                            ('id', 'split', 'repo', 'instance', 'teacher', 'family', 'decisions', 'characters')}
                            for i in selected[offset:offset + 50]])
                    elif parsed.path.startswith('/api/trace/'):
                        trace_id = int(parsed.path.removeprefix('/api/trace/'))
                        if not 0 <= trace_id < len(items):
                            self.send_error(404)
                            return
                        result = read_trace(corpus, items[trace_id], int(query.get('decision', ['0'])[0]))
                    else:
                        self.send_error(404)
                        return
                    body, mime = json.dumps(result, ensure_ascii=False).encode(), 'application/json; charset=utf-8'
            except ValueError as error:
                self.send_error(400, str(error))
                return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, default=ROOT / 'corpus-v1')
    parser.add_argument('--port', type=int, default=8767)
    args = parser.parse_args()
    items, report = source_index(args.corpus)
    print(f'Restored source preview: {len(items)} traces; final SFT windows pending', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(args.corpus, items, report)).serve_forever()


if __name__ == '__main__':
    main()
