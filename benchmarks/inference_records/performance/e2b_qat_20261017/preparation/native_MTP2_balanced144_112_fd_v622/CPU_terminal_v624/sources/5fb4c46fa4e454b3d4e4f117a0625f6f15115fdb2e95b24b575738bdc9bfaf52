import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_adk_native_graph_config import audit


class NativeGraphConfigTests(unittest.TestCase):
    def setUp(self):
        self.expected = dict(cudagraph_capture_sizes=[1, 512, 640], max_cudagraph_capture_size=640)
        self.flags = ['--compilation-config', json.dumps(self.expected)]
        self.command = ['vllm', 'serve', 'model', *self.flags]
        self.log = "CompilationConfig(cudagraph_capture_sizes=[1, 512, 640])"

    def test_native_headers_and_both_actual_argument_lists(self):
        result = audit(self.expected, self.flags, self.command, self.log + '\n' + self.log)
        self.assertEqual(result['matching_headers'], 2)
        self.assertEqual(result['native_capture_sizes'], [1, 512, 640])

    def test_missing_duplicate_or_changed_actual_configuration_fails(self):
        changed = ['--compilation-config', json.dumps(dict(self.expected, max_cudagraph_capture_size=512))]
        for args in ([], self.flags + self.flags, changed):
            with self.subTest(args=args), self.assertRaises(AssertionError):
                audit(self.expected, args, self.command, self.log)
            with self.subTest(command=args), self.assertRaises(AssertionError):
                audit(self.expected, self.flags, args, self.log)

    def test_missing_changed_or_inconsistent_native_headers_fail(self):
        for log in ('', 'cudagraph_capture_sizes=[1, 512]',
                    self.log + '\ncudagraph_capture_sizes=[1, 512]'):
            with self.subTest(log=log), self.assertRaises(AssertionError):
                audit(self.expected, self.flags, self.command, log)

    def test_unsorted_or_inconsistent_expected_sizes_fail(self):
        for expected in (dict(self.expected, cudagraph_capture_sizes=[640, 512, 1]),
                         dict(self.expected, max_cudagraph_capture_size=512)):
            with self.subTest(expected=expected), self.assertRaises(AssertionError):
                audit(expected, self.flags, self.command, self.log)


if __name__ == '__main__':
    unittest.main()
