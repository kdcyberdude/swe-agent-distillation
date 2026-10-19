import multiprocessing
from pathlib import Path
import sys
import time
from types import ModuleType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'official_adk'))
from setup_admission import limit_setup


@pytest.fixture
def runner(monkeypatch):
    swegemma, harness, agent = [ModuleType(name) for name in ('swegemma', 'swegemma.harness', 'swegemma.harness.agent_runner')]
    swegemma.harness = harness
    harness.agent_runner = agent
    for module in (swegemma, harness, agent):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    agent.setup_container_wheels = lambda *a, **k: ('wheels', a, k)
    agent.setup_baseline_commit = lambda *a, **k: ('baseline', a, k)
    return agent


def test_native_arguments_results_and_aliases_survive_setup_gate(tmp_path, runner):
    episode = tmp_path / 'episodes/task'
    episode.mkdir(parents=True)
    original_start, original_finish = runner.setup_container_wheels, runner.setup_baseline_commit
    with limit_setup(episode, 2):
        assert runner.setup_container_wheels(1, config='same') == ('wheels', (1,), dict(config='same'))
        assert runner.setup_baseline_commit(1, 'baseline') == ('baseline', (1, 'baseline'), {})
    assert runner.setup_container_wheels is original_start
    assert runner.setup_baseline_commit is original_finish


@pytest.mark.parametrize('where', ['start', 'middle', 'finish'])
def test_failures_release_slot_and_restore_native_aliases(tmp_path, runner, where):
    episode = tmp_path / 'episodes/task'
    episode.mkdir(parents=True)
    def fail(*a, **k):
        raise RuntimeError('native failure')
    if where == 'start':
        runner.setup_container_wheels = fail
    if where == 'finish':
        runner.setup_baseline_commit = fail
    original_start, original_finish = runner.setup_container_wheels, runner.setup_baseline_commit
    with pytest.raises(RuntimeError, match='native failure'):
        with limit_setup(episode, 1):
            runner.setup_container_wheels()
            if where == 'middle':
                fail()
            runner.setup_baseline_commit()
    import fcntl
    with (tmp_path / 'setup_slots/0').open() as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert runner.setup_container_wheels is original_start
    assert runner.setup_baseline_commit is original_finish


def test_actual_forked_setups_serialize_and_release_before_inference(tmp_path, runner):
    episode = tmp_path / 'episodes/task'
    episode.mkdir(parents=True)
    context = multiprocessing.get_context('fork')
    active, maximum = context.Value('i', 0), context.Value('i', 0)
    def child():
        with limit_setup(episode, 1):
            runner.setup_container_wheels()
            with active.get_lock():
                active.value += 1
                maximum.value = max(maximum.value, active.value)
            time.sleep(.05)
            with active.get_lock():
                active.value -= 1
            runner.setup_baseline_commit()
            # An inference/tool phase can hold the context after setup releases.
            time.sleep(.1)
    workers = [context.Process(target=child) for _ in range(3)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(5)
        if worker.is_alive():
            worker.kill()
            worker.join()
        assert worker.exitcode == 0
    assert maximum.value == 1 and active.value == 0


def test_installed_ADK_setup_aliases_preserve_native_calls(tmp_path):
    native = pytest.importorskip('swegemma.harness.agent_runner')
    from types import SimpleNamespace
    commands = []
    class Sandbox:
        def exec(self, container, command, **kwargs):
            commands.append((container, command, kwargs))
            return SimpleNamespace(exit_code=0, stdout='1\n', stderr='')
    sandbox = Sandbox()
    episode = tmp_path / 'episodes/task'
    episode.mkdir(parents=True)
    original = native.setup_container_wheels, native.setup_baseline_commit
    with limit_setup(episode, 1):
        assert native.setup_container_wheels(sandbox, 'fixture', SimpleNamespace()) is None
        assert native.setup_baseline_commit(sandbox, 'fixture', 'baseline') is None
    assert (native.setup_container_wheels, native.setup_baseline_commit) == original
    assert commands and all(row[0] == 'fixture' for row in commands)
    assert any('git ' in row[1] for row in commands)
