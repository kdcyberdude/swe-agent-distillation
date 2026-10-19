from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import inference_adk_31b_cast_policy_prefix as cast


def rows():
    return [dict(worker_rank=i, compiler_policy=dict(deterministic=False, batch_invariant=False, effective_deterministic=False,
        global_deterministic=False, deterministic_env='0', batch_invariant_env='0', vllm_batch_invariant=False,
        vllm_batch_invariant_env='0', model_dtype='torch.bfloat16', emulate_precision_casts=True, emulate_precision_casts_env='1')) for i in range(6)]


class PipelineCast(unittest.TestCase):
    def test_new_policy_keeps_original_other_flags_and_exactly_one_cast_flag(self):
        def configure(benchmark, spec, cache):
            benchmark.normalize = lambda *a: dict(vllm_extra_args=['--worker-extension-cls', 'old.Observer'])
            benchmark.docker_command = lambda *a: ['docker', 'run', '--entrypoint', 'python', 'image']
        benchmark = SimpleNamespace()
        with patch.object(cast.base.replay.diagnostic.canary.target, 'configure', configure):
            cast.base.configure(benchmark, {}, None, policy=cast.POLICY, extension=cast.EXTENSION)
        config = benchmark.normalize({}); self.assertEqual(config['vllm_extra_args'][-1], cast.EXTENSION)
        command = benchmark.docker_command(config, None, None, None)
        for key, value in cast.POLICY.items():
            self.assertEqual(command.count(key+'='+value), 1)

    def test_missing_or_wrong_policy_stops_before_any_prefix(self):
        invalid = [rows()[:-1], rows(), rows()]
        invalid[1][3]['compiler_policy']['emulate_precision_casts'] = False
        invalid[2][3]['compiler_policy']['batch_invariant'] = True
        cast.verify_policy(rows())
        for value in invalid:
            with self.subTest(rows=value), tempfile.TemporaryDirectory() as name, patch.object(cast, 'post', return_value=dict(results=value)), patch.object(cast.base.replay, 'screen') as prefix:
                with self.assertRaises(ValueError):
                    cast.screen([], dict(port=0), Path(name), None, clock=lambda: 0, spec={})
                prefix.assert_not_called()


if __name__ == '__main__':
    unittest.main()
