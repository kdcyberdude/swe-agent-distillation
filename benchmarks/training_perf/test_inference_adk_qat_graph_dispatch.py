from types import SimpleNamespace
import unittest

from inference_adk_qat_graph_dispatch import observe


class GraphDispatchTests(unittest.TestCase):
    def test_native_arguments_return_identity_and_actual_dispatch_are_preserved(self):
        calls = []
        result = SimpleNamespace(cg_mode=SimpleNamespace(name='FULL'), num_tokens=128,
                                 num_reqs=128, uniform_token_count=None, max_query_len=128)
        replay_result = object()

        class Dispatcher:
            decode_query_len = 1
            def dispatch(self, requests, tokens, uniform_tokens, active_loras, *args, **kwargs):
                calls.append((self, requests, tokens, uniform_tokens, active_loras, args, kwargs))
                return result
            def run_fullgraph(self, descriptor):
                self.last_replayed = descriptor
                return replay_result

        report = observe(Dispatcher)
        instance = Dispatcher()
        self.assertIs(instance.dispatch(3, 91, None, 0, 'extra', max_query_len=41), result)
        self.assertEqual(calls, [(instance, 3, 91, None, 0, ('extra',), dict(max_query_len=41))])
        self.assertIs(instance.run_fullgraph(result), replay_result)
        self.assertIs(instance.last_replayed, result)
        row = report()['records'][0]
        self.assertEqual((row['mode'], row['num_tokens'], row['padded_tokens'], row['uniform_decode']), ('FULL', 91, 128, False))
        self.assertEqual((row['input_max_query_len'], row['capture_max_query_len']), (41, 128))
        self.assertEqual(report(reset=True)['calls'], 1)
        self.assertEqual(report()['calls'], 0)
        self.assertEqual(report()['native_full_replays'], 0)

    def test_native_exception_is_preserved_without_a_success_record(self):
        error = RuntimeError('native failure')

        class Dispatcher:
            def dispatch(self, *args, **kwargs):
                raise error
            def run_fullgraph(self, descriptor):
                raise error

        report = observe(Dispatcher)
        with self.assertRaises(RuntimeError) as raised:
            Dispatcher().dispatch(12, 12, 1, 0)
        self.assertIs(raised.exception, error)
        self.assertEqual(report()['calls'], 0)


if __name__ == '__main__':
    unittest.main()
