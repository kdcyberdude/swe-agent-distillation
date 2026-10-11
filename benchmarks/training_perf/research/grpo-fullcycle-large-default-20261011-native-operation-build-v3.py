"""Extend frozen v2 with root-reviewed installed source closure only."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-large-default-20261011-'


def worker_source():
    source = (HERE / (PREFIX + 'native-operation-worker-v2.py')).read_text()
    source = source.replace("PREFIX + 'native-operation-PREP-v2.json'", "PREFIX + 'native-operation-PREP-v3.json'")
    source = source.replace("AP = HERE / (PREFIX + 'native-operation-admitted-v2.json')",
                            "AP = HERE / 'grpo-fullcycle-root-default-20261011-native-operation-admitted-v3.json'")
    before = "    require(set(review) == {'path', 'sha256'} and Path(review['path']).is_relative_to(HERE)\n            and sha(review['path']) == review['sha256'], 'Root review bytes pinned')"
    after = "    review_sources(plan)"
    assert source.count(before) == 1
    source = source.replace(before, after, 1)
    before = "    return {**plan['source_sha256'], str(PREP): sha(PREP), str(AP): sha(AP), review['path']: review['sha256']}"
    after = "    return {**plan['source_sha256'], **review_sources(plan), str(PREP): sha(PREP), str(AP): sha(AP), review['path']: review['sha256']}"
    assert source.count(before) == 1
    source = source.replace(before, after, 1)
    seam = '\ndef admission(path):'
    added = '''
def review_sources(plan):
    """Hash-bound root endpoint closure, not a whole installed framework scan."""
    review = plan['root_admission']['review']
    require(set(review) == {'path', 'sha256'}, 'Exact root review reference')
    path = Path(review['path'])
    require(path.is_absolute() and path.is_relative_to(HERE) and path.is_file()
            and not path.is_symlink() and path.stat().st_size <= 2**20,
            'Bounded local root review file')
    raw = path.read_bytes()
    require(len(raw) <= 2**20 and hashlib.sha256(raw).hexdigest() == review['sha256'],
            'Root review bytes pinned')
    additional = json.loads(raw)['additional_source_sha256']
    require(isinstance(additional, dict) and 0 < len(additional) <= 512,
            'Explicit nonempty bounded root-reviewed installed/local source endpoints')
    total = 0
    for name, digest in additional.items():
        endpoint = Path(name)
        require(endpoint.is_absolute() and endpoint.suffix == '.py' and endpoint.is_file()
                and endpoint.stat().st_size <= 2**20 and isinstance(digest, str)
                and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest),
                'Bounded exact Python source endpoint')
        total += endpoint.stat().st_size
        require(total <= 64*2**20, 'Bounded64MiB installed/local endpoint closure')
        require(name not in plan['source_sha256'] or plan['source_sha256'][name] == digest,
                'No conflicting source identity between PREP and review')
        require(sha(endpoint) == digest, 'Installed/local endpoint changed: ' + name)
    return additional

'''
    assert source.count(seam) == 1
    source = source.replace(seam, added + seam, 1)
    ast.parse(source)
    return source


def main():
    worker = HERE / (PREFIX + 'native-operation-worker-v3.py')
    controller = HERE / (PREFIX + 'native-operation-controller-v3.py')
    worker.write_text(worker_source())
    source = (HERE / (PREFIX + 'native-operation-controller-v2.py')).read_text()
    source = source.replace("PREFIX + 'native-operation-worker-v2.py'", "PREFIX + 'native-operation-worker-v3.py'")
    ast.parse(source)
    controller.write_text(source)
    prep = json.loads((HERE / (PREFIX + 'native-operation-PREP-v2.json')).read_text())
    prep['schema'] = 'grpo_native_complete_group_operation_PREP_v3'
    prep['job_label'] = 'grpo31-native-complete-group56-59-32k-held-v3'
    pins = prep['source_sha256']
    for name in ('worker', 'controller'):
        del pins[str(HERE / (PREFIX + 'native-operation-' + name + '-v2.py'))]
    for path in (worker, controller):
        pins[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    prep['dispatch_hold_reasons'][1] = 'Root review must bind additional_source_sha256 for imported installed/local endpoints'
    plan = HERE / (PREFIX + 'native-operation-PREP-v3.json')
    plan.write_text(json.dumps(prep, indent=2) + '\n')
    queue = json.loads((HERE / (PREFIX + 'native-operation-queue-PREP-v2.json')).read_text())
    queue['label'] = prep['job_label']
    queue['command'][1] = str(controller)
    queue['source_sha256'] = {**pins, str(plan): hashlib.sha256(plan.read_bytes()).hexdigest()}
    (HERE / (PREFIX + 'native-operation-queue-PREP-v3.json')).write_text(json.dumps(queue, indent=2) + '\n')


if __name__ == '__main__':
    main()
