"""Synthetic metadata tests; no model outputs, datasets or GPU jobs are generated."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PREP = Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation'
sys.path.insert(0, str(PREP))
import cast_quality_coverage as coverage


class Coverage(unittest.TestCase):
    def fixture(self, temporary, count=17):
        root = temporary/'repo'; here = temporary/'prep'; here.mkdir(); self.root, self.here = root, here
        keys = [(kind, i) for kind, n in (('gsm8k', 1319), ('humaneval', 164), ('retrieval', 18)) for i in range(n)]
        groups = [keys[i:i+89] for i in range(0, len(keys), 89)]
        originals = {key: i < 1458 for i, key in enumerate(keys)}
        plan = dict(proposed_shards=[dict(cases=[dict(dataset=k, zero_based_dataset_index=i) for k, i in group], original_correct_cases=sum(originals[key] for key in group)) for group in groups])
        self.write(here/'cast_full_quality_partition_CPU_v2.json', plan)
        paths = []
        for number, group in enumerate(groups[:count]):
            grades = [dict(dataset=k, index=i, original_B1_passed=originals[k, i], candidate_passed=originals[k, i]) for k, i in group]
            paths.append(self.make(number, 0, grades, len(grades), True))
        return paths

    @staticmethod
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value))

    def make(self, number, offset, grades, expected, complete):
        label = f'fixture{number:02d}-{offset:03d}'; job = self.root/'benchmarks/results/training_perf/gpu_queue/jobs'/label
        spec_path = self.here/f'cast_quality_shard{number:02d}_offset{offset:03d}_v2_spec.json'
        spec = dict(full_quality_plan_sha256=coverage.sha(self.here/'cast_full_quality_partition_CPU_v2.json'), image_id='fixture',
            overrides=dict(port=20400+number), serving_gpu_uuids=['fixture']*6, pp_layer_partition=[12, 12, 8, 9, 7, 12],
            model_config_sha256='fixture', weight_bytes=123, weight_mtime_ns=456, quality_admission_sha256='fixture')
        self.write(spec_path, spec); self.archive(job, spec_path)
        path = self.here/f'cast_quality_shard{number:02d}_offset{offset:03d}_closed_audit_v2.json'
        self.write(path, dict(closed=True, receipt=dict(label=label, exit_code=0), independent_grades=grades, expected_cases=expected,
            completed_responses=len(grades), completed_segment_no_loss_qualified=True, shard_no_loss_qualified=complete,
            native_correct_candidate_incorrect=[]))
        return path

    def archive(self, job, spec):
        digest = coverage.sha(spec); self.write(job/'job.json', dict(source_sha256={str(spec): digest}))
        target = job/'sources'/digest; target.parent.mkdir(exist_ok=True); target.write_bytes(spec.read_bytes())

    def evaluate(self):
        with patch.object(coverage, 'ROOT', self.root), patch.object(coverage, 'HERE', self.here):
            return coverage.coverage()

    def test_one_successful_shard_cannot_qualify_all1501_cases(self):
        with tempfile.TemporaryDirectory() as name:
            self.fixture(Path(name), 1); result = self.evaluate()
            self.assertEqual(result['independently_qualified_cases'], 89); self.assertEqual(result['remaining_cases'], 1412)
            self.assertFalse(result['full_quality_qualified'])

    def test_all_fixed_first_responses_and_original_obligations_are_required(self):
        with tempfile.TemporaryDirectory() as name:
            self.fixture(Path(name)); result = self.evaluate()
            self.assertTrue(result['full_quality_qualified']); self.assertEqual(result['qualified_original_correct_cases'], 1458)
            self.assertFalse(result['sustained_50pct_qualified'])

    def test_qualified_deadline_fragment_can_continue_without_resampling(self):
        with tempfile.TemporaryDirectory() as name:
            paths = self.fixture(Path(name)); first = json.loads(paths[0].read_text()); all_rows = first['independent_grades']
            first.update(independent_grades=all_rows[:31], completed_responses=31, shard_no_loss_qualified=False); self.write(paths[0], first)
            self.make(0, 31, all_rows[31:], 58, True)
            self.assertTrue(self.evaluate()['full_quality_qualified'])

    def test_duplicate_preferred_responses_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            paths = self.fixture(Path(name)); duplicate = self.here/'cast_quality_shard00_offset000_closed_audit_v3.json'
            duplicate.write_bytes(paths[0].read_bytes())
            with self.assertRaises(AssertionError): self.evaluate()

    def test_different_inference_configurations_cannot_be_combined(self):
        with tempfile.TemporaryDirectory() as name:
            paths = self.fixture(Path(name)); audit = json.loads(paths[-1].read_text()); job = self.root/'benchmarks/results/training_perf/gpu_queue/jobs'/audit['receipt']['label']
            spec = self.here/'cast_quality_shard16_offset000_v2_spec.json'; value = json.loads(spec.read_text()); value['quality_admission_sha256'] = 'different'; self.write(spec, value); self.archive(job, spec)
            with self.assertRaises(AssertionError): self.evaluate()

    def test_false_green_cannot_hide_a_new_correct_case_loss(self):
        with tempfile.TemporaryDirectory() as name:
            paths = self.fixture(Path(name)); audit = json.loads(paths[0].read_text()); audit['independent_grades'][0]['candidate_passed'] = False; self.write(paths[0], audit)
            with self.assertRaises(AssertionError): self.evaluate()


if __name__ == '__main__':
    unittest.main()
