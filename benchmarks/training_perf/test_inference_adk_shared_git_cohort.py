from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_adk_shared_git_cohort import worktree


class CohortWorktreeTests(unittest.TestCase):
    def test_omits_only_root_git_storage(self):
        names = ['.', '.git', '.git/index', 'src', 'src/.git/config', '.gitignore', 'payload']
        state = dict(entries={name: dict(path=name) for name in names},
            identities={name: [1, i] for i, name in enumerate(names)}, internal_hardlinks=[])
        result = worktree(state)
        self.assertEqual(set(result['entries']), set(names) - {'.git', '.git/index'})
        self.assertEqual(set(result['identities']), set(result['entries']))
        self.assertIn('.git/index', state['entries'])

    def test_preserves_remaining_internal_hardlink_groups(self):
        names = ['a', 'b', 'c', '.git/index']
        state = dict(entries={name: {} for name in names}, identities={},
            internal_hardlinks=[['a', 'b', '.git/index'], ['c', '.git/index']])
        self.assertEqual(worktree(state)['internal_hardlinks'], [['a', 'b']])


if __name__ == '__main__':
    unittest.main()
