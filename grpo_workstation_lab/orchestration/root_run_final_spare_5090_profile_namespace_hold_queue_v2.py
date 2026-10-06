"""Original queue with its known pre-CUDA profile namespace failure held separately."""
from types import FunctionType
import root_run_final_spare_5090_queue_v1 as original

globals().update({name: value for name, value in vars(original).items() if not name.startswith('__')})
QUEUE = LAB / 'reports/ROOT_final_spare_5090_probe_queue_profile_namespace_hold_v2.json'
OUT = LAB / 'reports/final_spare_5090_profile_namespace_hold_queue_execution_v2'
for name, value in tuple(vars(original).items()):
    if isinstance(value, FunctionType) and value.__globals__ is vars(original):
        globals()[name] = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)


def preflight():
    old = original.preflight()
    queue = json.loads(QUEUE.read_text())
    expected = [row for row in old['queue'] if row['id'] != 'V8GLOBAL8767PROFILE5090V1']
    if len(expected) != 4 or queue['queue'] != expected or queue['ROOT_environment'] != old['ROOT_environment']:
        raise RuntimeError('Only the known profile failure may be deferred')
    if queue['original_queue'] != {'path': str(original.QUEUE), 'sha256': original.QUEUE_SHA}:
        raise RuntimeError('Exact original queue required')
    proof = queue['failed_local_terminal']
    if digest(Path(proof['path'])) != proof['sha256'] or json.loads(Path(proof['path']).read_text())['classification'] != 'pre_started_runtime_failure':
        raise RuntimeError('Actual pre-CUDA failure required')
    return queue


QUEUE_SHA = digest(QUEUE)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--final-owner-sha')
    args = parser.parse_args()
    main(args.execute, args.final_owner_sha)
