import json
from pathlib import Path
import unittest
import vllm_control


class NativeCommandTests(unittest.TestCase):
    def test_stock_changes_only_the_two_custom_hooks(self):
        command = json.loads((Path(__file__).parent / 'original_server_config.json').read_text())['server_command']
        stock = vllm_control.server_arguments(command, 'stock')
        self.assertEqual(len(command) - len(stock), 4)
        self.assertNotIn('--scheduler-cls', stock)
        self.assertNotIn('--worker-extension-cls', stock)
        for flag, value in [('--max-model-len', '32768'), ('--data-parallel-size', '6'),
                            ('--max-num-seqs', '128'), ('--max-num-batched-tokens', '8192')]:
            self.assertEqual(stock[stock.index(flag) + 1], value)
        self.assertEqual(vllm_control.server_arguments(command, 'hooks'), command)


if __name__ == '__main__':
    unittest.main()
