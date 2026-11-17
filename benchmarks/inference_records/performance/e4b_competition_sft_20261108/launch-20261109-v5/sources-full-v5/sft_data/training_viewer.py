"""Read-only browser for the exact E4B SFT windows used by the live run."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
DEFAULT_DATA = ROOT / 'e4b-summary-full-v11/replay'
DEFAULT_MANIFEST = ROOT / 'resume-20261107-v1/parent-manifest.snapshot.json'
DEFAULT_INDEX = ROOT / 'training-viewer/window-index-v1.sqlite3'
DEFAULT_TOKENIZER = Path('/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct')
HTML = Path(__file__).with_name('training_viewer.html')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build_index(data, manifest_path, index):
    """Index only the source files whose hashes were pinned by the trainer."""
    manifest = json.loads(manifest_path.read_text())
    fingerprint = sha256(manifest_path)
    index.parent.mkdir(parents=True, exist_ok=True)
    if index.exists():
        with sqlite3.connect(index) as db:
            stored = dict(db.execute('SELECT key, value FROM metadata'))
        if stored.get('manifest_sha256') != fingerprint or stored.get('data_root') != str(data.resolve()):
            raise ValueError('Existing index belongs to different training inputs')
        return
    temporary = index.with_name(index.name + f'.{os.getpid()}.tmp')
    try:
        with sqlite3.connect(temporary) as db:
            db.executescript('''
                CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE windows (id INTEGER PRIMARY KEY, split TEXT NOT NULL,
                  path TEXT NOT NULL, line INTEGER NOT NULL, kind TEXT NOT NULL,
                  family TEXT NOT NULL, repo TEXT NOT NULL, instance TEXT NOT NULL,
                  teacher TEXT NOT NULL, summary_number INTEGER NOT NULL,
                  token_count INTEGER NOT NULL, target_tokens INTEGER NOT NULL,
                  loss_start INTEGER NOT NULL);
                CREATE INDEX windows_split_id ON windows(split, id);
            ''')
            totals = {}
            for split in ('train', 'validation'):
                files = manifest['input_sha256'][split]
                count = 0
                for file_number, (relative, expected) in enumerate(files.items(), 1):
                    source = (data / relative).resolve()
                    if not source.is_relative_to(data.resolve()) or sha256(source) != expected:
                        raise ValueError(f'Training input hash mismatch: {relative}')
                    rows = []
                    with gzip.open(source, 'rt', encoding='utf-8') as stream:
                        for line, text in enumerate(stream):
                            row = json.loads(text)
                            ids, start = row['input_ids'], row['loss_start']
                            if not (0 < start < len(ids) <= 32768 and row['token_count'] == len(ids)
                                    and row['target_tokens'] == len(ids) - start):
                                raise ValueError(f'Invalid token boundary: {relative}:{line + 1}')
                            source_info, axes = row['source'], row['axes']
                            rows.append((split, relative, line, row['kind'], axes.get('family', ''),
                                source_info.get('repo', ''), source_info.get('instance_id', ''),
                                source_info.get('teacher', ''), row['summary_number'],
                                len(ids), row['target_tokens'], start))
                    db.executemany('''INSERT INTO windows(split,path,line,kind,family,repo,instance,
                        teacher,summary_number,token_count,target_tokens,loss_start)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)''', rows)
                    count += len(rows)
                    if file_number % 250 == 0:
                        print(f'Indexing {split}: {file_number}/{len(files)} episodes, {count} windows', flush=True)
                expected_count = manifest['cohorts'][split]['windows']
                if count != expected_count:
                    raise ValueError(f'{split} window count {count} != trainer count {expected_count}')
                totals[split] = count
            db.executemany('INSERT INTO metadata VALUES (?,?)', [
                ('manifest_sha256', fingerprint), ('data_root', str(data.resolve())),
                ('counts', json.dumps(totals))])
        os.replace(temporary, index)
        print(f'Index ready: {totals}', flush=True)
    finally:
        if temporary.exists():
            temporary.unlink()


def display_row(row, tokenizer):
    """Decode stored IDs and only color a text boundary if it is unambiguous."""
    ids, start = row['input_ids'], row['loss_start']
    if not (0 < start < len(ids) and len(ids) == row['token_count']
            and len(ids) - start == row['target_tokens']):
        raise ValueError('Stored target boundary is inconsistent')
    labels = [-100] * start + ids[start:]
    digest = hashlib.sha256(json.dumps(labels, sort_keys=True, ensure_ascii=False,
                          separators=(',', ':')).encode()).hexdigest()
    if digest != row['label_mask_sha256']:
        raise ValueError('Stored loss-mask hash does not match the tokens')
    options = dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
    full = tokenizer.decode(ids, **options)
    prefix = tokenizer.decode(ids[:start], **options)
    aligned = full.startswith(prefix)
    encoded = tokenizer(full, add_special_tokens=False)['input_ids']
    return dict(text=full, context=prefix if aligned else None,
                target=full[len(prefix):] if aligned else None,
                boundary_aligned=aligned, roundtrip_exact=encoded == ids,
                rendered_hash_matches=hashlib.sha256(full.encode()).hexdigest() == row['rendered_sha256'],
                ids=ids, pieces=tokenizer.convert_ids_to_tokens(ids),
                loss_start=start, token_count=len(ids), target_tokens=len(ids)-start,
                kind=row['kind'], summary_number=row['summary_number'],
                source={k: row['source'].get(k) for k in ('repo','instance_id','dataset_id','teacher')},
                axes=row['axes'])


def make_handler(data, index, tokenizer):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, content, mime):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(content)

        def json_response(self, value, status=200):
            self.send(status, json.dumps(value, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

        def do_GET(self):
            request = urlparse(self.path)
            try:
                if request.path == '/':
                    self.send(200, HTML.read_bytes(), 'text/html; charset=utf-8')
                elif request.path == '/api/windows':
                    params = parse_qs(request.query)
                    split = params.get('split', ['train'])[0]
                    kind = params.get('kind', [''])[0]
                    search = params.get('search', [''])[0].strip()[:150]
                    sort = params.get('sort', ['order'])[0]
                    offset = max(0, int(params.get('offset', ['0'])[0]))
                    orders = {'order': 'id ASC', 'tokens_desc': 'token_count DESC, id ASC',
                              'tokens_asc': 'token_count ASC, id ASC'}
                    if (split not in ('train', 'validation') or kind not in ('', 'action', 'summary')
                            or sort not in orders):
                        raise ValueError('Invalid filter')
                    where, args = ['split = ?'], [split]
                    if kind:
                        where.append('kind = ?'); args.append(kind)
                    if search:
                        where.append('(repo LIKE ? OR instance LIKE ? OR family LIKE ? OR teacher LIKE ?)')
                        args.extend(['%' + search + '%'] * 4)
                    clause = ' AND '.join(where)
                    with sqlite3.connect(index) as db:
                        db.row_factory = sqlite3.Row
                        count = db.execute('SELECT count(*) FROM windows WHERE ' + clause, args).fetchone()[0]
                        items = [dict(row) for row in db.execute('''SELECT id,kind,family,repo,instance,teacher,
                            summary_number,token_count,target_tokens FROM windows WHERE ''' + clause +
                            ' ORDER BY ' + orders[sort] + ' LIMIT 50 OFFSET ?', args + [offset])]
                        totals = json.loads(db.execute("SELECT value FROM metadata WHERE key='counts'").fetchone()[0])
                    self.json_response(dict(items=items, count=count, offset=offset, totals=totals))
                elif request.path.startswith('/api/trace/'):
                    row_id = int(request.path.removeprefix('/api/trace/'))
                    with sqlite3.connect(index) as db:
                        db.row_factory = sqlite3.Row
                        record = db.execute('SELECT split,path FROM windows WHERE id=?', (row_id,)).fetchone()
                        if record is None:
                            self.json_response({'error': 'Example not found'}, 404); return
                        items = [dict(row) for row in db.execute('''SELECT id,kind,summary_number,
                            token_count,target_tokens FROM windows WHERE split=? AND path=? ORDER BY line''',
                            (record['split'], record['path']))]
                    self.json_response(dict(split=record['split'], items=items))
                elif request.path.startswith('/api/window/'):
                    row_id = int(request.path.removeprefix('/api/window/'))
                    with sqlite3.connect(index) as db:
                        record = db.execute('SELECT path,line FROM windows WHERE id=?', (row_id,)).fetchone()
                    if record is None:
                        self.json_response({'error': 'Example not found'}, 404); return
                    source = (data / record[0]).resolve()
                    if not source.is_relative_to(data.resolve()):
                        raise ValueError('Invalid source path')
                    with gzip.open(source, 'rt', encoding='utf-8') as stream:
                        for number, text in enumerate(stream):
                            if number == record[1]:
                                self.json_response(display_row(json.loads(text), tokenizer)); return
                    raise ValueError('Indexed example is missing')
                else:
                    self.json_response({'error': 'Not found'}, 404)
            except (ValueError, KeyError, OSError, sqlite3.Error) as error:
                self.json_response({'error': str(error)}, 400)

        def log_message(self, format, *args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--index', type=Path, default=DEFAULT_INDEX)
    parser.add_argument('--tokenizer', type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    build_index(args.data, args.manifest, args.index)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(args.data, args.index, tokenizer))
    print(f'Training viewer listening at http://127.0.0.1:{args.port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
