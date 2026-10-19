from pathlib import Path
import tempfile
import unittest

from inference_adk_power_tail import wait_for_board_tail


class PowerTail(unittest.TestCase):
    def test_requires_actual_later_sample_for_every_device(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'boards.csv';path.write_text('uuid,monotonic_seconds\nA,11\nB,9\n');waits=[]
            def sleep(seconds):
                waits.append(seconds)
                with path.open('a') as f:f.write('B,11\n')
            result=wait_for_board_tail(path,10,['A','B'],clock=lambda:0,sleep=sleep)
            self.assertEqual(len(waits),1);self.assertTrue(result['all_devices_bracketed'])

    def test_ignores_partial_producer_row_until_newline(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'boards.csv';path.write_text('uuid,monotonic_seconds\nA,11\nB,11')
            def sleep(seconds):
                with path.open('a') as f:f.write('\n')
            result=wait_for_board_tail(path,10,['A','B'],clock=lambda:0,sleep=sleep)
            self.assertEqual(result['last_sample_monotonic_per_uuid']['B'],11)

    def test_missing_boundary_fails_without_invented_samples(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'boards.csv';text='uuid,monotonic_seconds\nA,11\nB,9\n';path.write_text(text);ticks=iter([0,4])
            with self.assertRaises(TimeoutError):wait_for_board_tail(path,10,['A','B'],clock=lambda:next(ticks),sleep=lambda _:None)
            self.assertEqual(path.read_text(),text)


if __name__=='__main__':unittest.main()
