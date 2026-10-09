"""CPU proof of exact published reset; no actor, Docker, reward or GPU run."""
import ast
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import e2b_public_episode_v2 as episode
import e2b_offpolicy_parent_v3 as parent

WORKSPACE = Path(__file__).with_name('e2b-snapshot-reset-v1-cpu-repro')/'workspace'
TASK = {'instance_id': 'fastapi_14301', 'base_commit': episode.BASE}
IDENTITY = {'snapshot_sha256': episode.SNAPSHOT_SHA}
HEAD = SimpleNamespace(returncode=0, stdout=episode.HEAD+'\n')


def git_command(argv, cwd):
    return subprocess.run(argv, cwd=cwd, text=True, capture_output=True, timeout=10)


class Snapshot(unittest.TestCase):
    def test_real_original_runner_extraction_clean_and_same_upstream_tree(self):
        result = episode.verify_snapshot_reset(TASK, IDENTITY, WORKSPACE, HEAD, git_command)
        self.assertEqual(result['base_commit'], episode.BASE)
        self.assertEqual(result['snapshot_head'], episode.HEAD)
        self.assertEqual(result['snapshot_tree'], result['upstream_tree'])
        self.assertTrue(result['fresh_index_worktree_clean'])
        self.assertNotEqual(result['base_commit'], result['snapshot_head'])
        self.assertNotIn('torch', sys.modules)

    def test_exact_task_snapshot_head_tree_and_dirty_files_rejected(self):
        for task, identity, head in (({**TASK, 'instance_id': 'fastapi_other'}, IDENTITY, HEAD),
                ({**TASK, 'base_commit': '0'*40}, IDENTITY, HEAD),
                (TASK, {'snapshot_sha256': '0'*64}, HEAD),
                (TASK, IDENTITY, SimpleNamespace(returncode=0, stdout='0'*40)),
                (TASK, IDENTITY, SimpleNamespace(returncode=1, stdout=episode.HEAD))):
            with self.assertRaises(ValueError):
                episode.verify_snapshot_reset(task, identity, WORKSPACE, head, lambda *a, **k: self.fail('failed guard reached git'))
        for tree, dirty in (('0'*40, ''), (episode.TREE, ' M tracked.py\n'),
                            (episode.TREE, 'A  staged.py\n'), (episode.TREE, '?? new.py\n'),
                            (episode.TREE, '!! ignored.py\n')):
            def changed(argv, **kwargs):
                return SimpleNamespace(returncode=0, stdout=tree+'\n' if argv[1]=='rev-parse' else dirty)
            with self.assertRaisesRegex(ValueError, 'tree or fresh'):
                episode.verify_snapshot_reset(TASK, IDENTITY, WORKSPACE, HEAD, changed)

    def test_actual_tracked_file_mutation_rejected_then_restored(self):
        path = WORKSPACE/'README.md'; original = path.read_bytes()
        try:
            path.write_bytes(original+b'\nCPU-only guard test\n')
            with self.assertRaisesRegex(ValueError, 'tree or fresh'):
                episode.verify_snapshot_reset(TASK, IDENTITY, WORKSPACE, HEAD, git_command)
        finally:
            path.write_bytes(original)
        self.assertTrue(episode.verify_snapshot_reset(TASK, IDENTITY, WORKSPACE, HEAD, git_command)['fresh_index_worktree_clean'])

    def test_inverse_episode_ast_preserves_original_runner_capture_grader_math(self):
        code = episode.module_source()
        code = code.replace('        reset = verify_snapshot_reset(task, identity, workspace, head, runner.command)',
            "        require(head.returncode == 0 and head.stdout.strip() == task['base_commit'], 'Fresh task reset differs from original commit')")
        code = code.replace("{**reset, 'snapshot_sha256': identity['snapshot_sha256'],",
            "{'base_commit': head.stdout.strip(), 'snapshot_sha256': identity['snapshot_sha256'],")
        code = code.replace('        RUNNER, Path(__file__), ORIGINAL_EPISODE, UPSTREAM_EVIDENCE, PARTITION, snapshot, density_path,',
            '        RUNNER, Path(__file__), PARTITION, snapshot, density_path,')
        self.assertEqual(ast.dump(ast.parse(code)), ast.dump(ast.parse(episode.SOURCE.read_text())))

    def test_private_parent_collector_selects_exact_reset_and_original_core(self):
        seen = []; original = SimpleNamespace(run=lambda *args: seen.append((args, original.collect_attempt, original.core)))
        with patch('e2b_public_episode_worker_v2.prepared', return_value=original):
            parent.collector_run({'same': 'actual q'}, 0, Path('/unused'))
        self.assertEqual(seen[0][0], ({'same': 'actual q'}, 0, Path('/unused')))
        self.assertEqual(seen[0][1].__code__.co_filename, str(episode.Path(episode.__file__).resolve()))
        runtime = parent.prepared()
        self.assertEqual(runtime.__file__, str(parent.Path(parent.__file__).resolve()))
        self.assertIs(runtime.main.__globals__['_offpolicy_collect'], parent.collector_run)
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main(verbosity=2)
