"""Private original synchronous chat transport with capacity for eight requests.

The sole body substitution is the completed-request cap2→8. All neutral-density,
one-active-request, output512, terminal, HTTP and disarm checks stay unchanged.
"""
from pathlib import Path

from e2b_public_episode_v1 import require, sha

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'e2b_chat_capture_v1.py'
SOURCE_SHA = '65c1c3e677caaca6e637fc2656e7948475fd5ffe3f7c15bb7bea6139200ab290'
CLASS = 'e2b_chat_capture_eight_request_resume_20261008.Capture'


def module_source():
    require(sha(SOURCE) == SOURCE_SHA, 'Frozen original synchronous capture changed')
    code = SOURCE.read_text()
    before, after = 'len(self.rows) < 2', 'len(self.rows) < 8'
    require(code.count(before) == 1, 'Unique completed-request capacity seam changed')
    return code.replace(before, after)


namespace = {'__name__': '_e2b_eight_request_chat_capture', '__file__': str(SOURCE)}
exec(compile(module_source(), str(SOURCE) + ':private-eight-request-capacity', 'exec'), namespace)
Capture = namespace['Capture']


def binding():
    return {'module': str(Path(__file__).resolve()), 'module_sha256': sha(__file__),
        'declared_class': CLASS, 'actual_class_module': Capture.__module__,
        'original_source': str(SOURCE), 'original_source_sha256': SOURCE_SHA,
        'max_completed_acting_requests': 8, 'max_tokens_per_request': 512,
        'one_active_acting_request': True, 'neutral_sampler_terminal_body_unchanged': True,
        'sampler_or_model_arithmetic_changes': False}


def install_capture(worker, packet, output):
    require(packet['chat_capture_policy'] == binding()
        and packet['source_sha256'].get(str(Path(__file__).resolve())) == sha(__file__)
        and packet['source_sha256'].get(str(SOURCE)) == SOURCE_SHA,
        'Sealed private eight-request capture policy required')
    require(Path(worker.__file__).resolve() == HERE / 'e2b_public_episode_worker_v1.py'
        and worker.run.__globals__ is vars(worker), 'Private original collector Capture lookup differs')
    from e2b_chat_capture_v1 import Capture as original
    require(worker.Capture is original, 'Original private collector Capture route already changed')
    worker.Capture = Capture
    require(worker.run.__globals__['Capture'] is Capture, 'Private run/capture closure did not bind the new class')
    output = Path(output)
    path = output.parent / (output.name + '-capture-route.json')
    namespace['write'](path, {'schema': 'e2b_eight_request_capture_route_v1',
        'binding': binding(), 'worker_source': str(Path(worker.__file__).resolve()),
        'worker_source_sha256': sha(worker.__file__),
        'actual_Capture_global_is_private_class': True,
        'actual_run_globals_are_private_worker': True,
        'request_or_reward_arithmetic_changes': False})
    return path
