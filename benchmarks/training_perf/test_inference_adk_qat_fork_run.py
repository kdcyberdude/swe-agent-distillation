from pathlib import Path

from benchmarks.training_perf import inference_adk_qat_fork_run as driver


def test_fork_client_receives_the_canonical_task_and_absolute_shared_deadline(monkeypatch):
    monkeypatch.setattr(driver.time, 'monotonic', lambda: 1000.)
    task = dict(instance_id='fastapi_5077', number=21, episode_key='fastapi_5077--r2-lane3')
    command = driver.episode_command(Path('/prepared/fork_worker.py'), Path('/run'), task, 6.5)
    assert command[1:3] == ['/prepared/fork_worker.py', 'task']
    assert command[command.index('--instance') + 1] == 'fastapi_5077'
    assert command[command.index('--episode-key') + 1] == task['episode_key']
    assert float(command[command.index('--deadline') + 1]) == 1006.5
