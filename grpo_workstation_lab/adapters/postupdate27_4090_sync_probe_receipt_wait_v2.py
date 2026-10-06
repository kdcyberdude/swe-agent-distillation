"""Same receipt publication wait on the unchanged live 4090 actor27."""
import time
from types import FunctionType
import postupdate27_4090_sync_probe_v1 as frozen

for name, value in frozen.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

UNIT = 'grpo-lab-postupdatesyncprobe27_4090receiptwaitv2.service'
EXPERIMENT_ID = 'POSTUPDATESYNCPROBE27_4090RECEIPTWAITV2'
WAIT_SECONDS = 10


def join(manifest, body, response):
    output = Path(manifest['resource_request']['artifact_root'])
    digest = hashlib.sha256(response['id'].encode()).hexdigest()
    save(output / f'http-response-{digest}.json', {'request': body, 'response': response})
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        service_gate(manifest)
        try:
            return frozen.join(manifest, body, response)
        except (FileNotFoundError, json.JSONDecodeError):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(.05, remaining))


assert frozen.run.__code__.co_consts.count('POSTUPDATESYNCPROBE27_4090V1') == 1
run = FunctionType(frozen.run.__code__.replace(co_consts=tuple(
    EXPERIMENT_ID if value == 'POSTUPDATESYNCPROBE27_4090V1' else value
    for value in frozen.run.__code__.co_consts)), globals(), 'run')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    FunctionType(_owner_gate.__code__, {**_owner_gate.__globals__, 'UNIT': UNIT})(args.manifest.resolve().parent)
    print(json.dumps(run(args.manifest.resolve())), flush=True)
