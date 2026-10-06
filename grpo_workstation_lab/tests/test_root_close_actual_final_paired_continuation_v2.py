"""Original fresh error rows are retained; status and seed cannot drift."""
import copy
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest

LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB / 'orchestration'))
import root_close_actual_final_paired_continuation_v2 as h


class Checks(unittest.TestCase):
    def test_error_metadata_only_normalized_seed_and_status_refused(self):
        manifest, _ = h.immutable_inputs(); recovery = h.checked(h.RECOVERY)
        saved = {row['attempt_index']: h.checked(row['result']) for row in recovery['saved_attempts']}
        published, episodes = {}, []
        for expected in manifest['episodes']:
            i = expected['attempt_index']
            if i in saved: episodes.append(saved[i]); continue
            row = {'rollout_index': i, 'seed': expected['seed'], 'status': 'error', 'failure_counted': True,
                'output_directory': expected['output_directory'], 'Docker_cleanup_verified': True}
            published[Path(expected['output_directory']) / 'collection_attempt_result_v1.json'] = row
            episodes.append({**row, **{key: expected[key] for key in ('arm', 'task_number', 'instance_id')}})
        report = {'kind': 'paired_internal_validation_v1', 'planned_attempts': 8, 'terminal_attempts': 8,
            'episodes': episodes, 'retry_count': 0, 'validation_only': True, 'optimizer_admission': False,
            'actual_six_iteration_completion': manifest['actual_six_iteration_completion'],
            'failure_attempts_including_unresolved': 8, 'saved_attempt_recovery': h.RECOVERY,
            'saved_attempts': [0, 2], 'new_attempts': [1, 3, 4, 5, 6, 7],
            'continuation_budget_amendment': manifest['continuation_budget_amendment'],
            'original_collector_failure': recovery['original_collector_failure'],
            **h.original_summary(episodes)}
        sha = {path: digest for row in saved.values() for path, digest in row['raw_source_sha256'].items()}
        validate = FunctionType(h.interpret.__code__, {**h.interpret.__globals__,
            'load': lambda path: published[path], 'owned': SimpleNamespace(sha=lambda path: sha[str(path)])})
        self.assertEqual(validate(report, manifest)['status'], 'incomplete_capture')
        bad = copy.deepcopy(report); bad['episodes'][1]['seed'] += 1
        with self.assertRaises(RuntimeError): validate(bad, manifest)
        bad = copy.deepcopy(report); bad['episodes'][1]['status'] = 'timeout'
        with self.assertRaises(RuntimeError): validate(bad, manifest)
        self.assertIs(h.close.__code__, h._continuation_closure_source.close.__code__)
        self.assertIs(h.close.__globals__['interpret'], h.interpret)


if __name__ == '__main__': unittest.main()
