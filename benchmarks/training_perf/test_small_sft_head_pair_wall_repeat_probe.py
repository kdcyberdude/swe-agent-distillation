"""Retain completion boundaries and include every one of the63 paired samples."""
import ast
import inspect

from benchmarks.training_perf import small_sft_head_pair_wall_repeat_probe as probe
from benchmarks.training_perf import test_small_sft_head_pair_wall_probe as original


def test_repeat_source_and_async_completion_preserve_original_wall_contract(monkeypatch):
    monkeypatch.setattr(original, 'probe', probe)
    original.test_wall_probe_preserves_work_barriers_and_device_synchronizations()
    original.test_wall_sample_includes_async_compute_and_transfer_completion()


def test_joint_samples_include_last_outlier_and_both_ranks():
    tree = ast.parse(probe.rewrite(inspect.getsource(probe.parent.main)))
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == 'joint')
    peers = [dict(samples=[dict(wall_seconds=.175) for _ in range(63)]),
             dict(samples=[dict(wall_seconds=.176) for _ in range(63)])]
    peers[0]['samples'][62]['wall_seconds'] = .400
    peers[1]['samples'][61]['wall_seconds'] = .350
    joint = eval(compile(ast.Expression(body=node.value), 'all63_pair_maxima', 'eval'),
                 dict(peers=peers))
    assert len(joint) == 63 and joint[:61] == [.176]*61
    assert joint[61:] == [.350, .400]
