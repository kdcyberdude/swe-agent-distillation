import json
from pathlib import Path
import runpy
import tempfile
import unittest


class SupplyTests(unittest.TestCase):
    def analyze(self, rows):
        script = Path(__file__).resolve().parents[1] / 'inference_records/performance/e2b_qat_20261017/preparation/analyze_supply_v482.py'
        function = runpy.run_path(str(script))['analyze']
        with tempfile.TemporaryDirectory() as directory:
            here = Path(directory)
            prep = here / 'host_supply_restored_v476'
            prep.mkdir()
            run = here / 'run'
            (run / 'performance').mkdir(parents=True)
            (prep / 'supply_input_v480.json').write_text(json.dumps(dict(run=str(run),
                GPU_receipt=dict(exit_code=0, timed_out=False))))
            (run / 'performance/window.json').write_text(json.dumps(dict(start_monotonic=1, end_monotonic=2)))
            for actor, events in enumerate(rows):
                path = run / 'episodes' / str(actor)
                path.mkdir(parents=True)
                (path / 'actor_stderr.log').write_text(''.join(json.dumps(dict(type='setup_admission',
                    slots=16, slot=slot, event=event, monotonic_ns=timestamp * 10**9, held=True)) + '\n'
                    for slot, event, timestamp in events))
            function.__globals__['HERE'] = here
            return function('synthetic')

    def test_all_sixteen_slots_conserve_capacity_including_slot_fifteen(self):
        value = self.analyze([[(slot, 'waiting', 0), (slot, 'acquired', .5),
            (slot, 'released', 3)] for slot in range(16)])
        self.assertEqual(value['slot_busy_seconds'], [1.] * 16)
        self.assertEqual(value['fraction_of_slot_capacity_busy'], 1)
        self.assertEqual(value['idle_slot_seconds_while_actors_wait'], 0)

    def test_waiting_actors_and_idle_capacity(self):
        rows = [[(0, 'waiting', 0), (0, 'acquired', .5), (0, 'released', 3)]]
        rows += [[(0, 'waiting', 0)] for _ in range(15)]
        value = self.analyze(rows)
        self.assertEqual(value['average_waiting_actors'], 15)
        self.assertEqual(value['fraction_of_slot_capacity_busy'], 1 / 16)
        self.assertEqual(value['idle_slot_seconds_while_actors_wait'], 15)

    def test_event_coverage_must_bracket_the_complete_window(self):
        with self.assertRaises(AssertionError):
            self.analyze([[(15, 'waiting', 0), (15, 'acquired', .5)]])

    def test_handoff_overlap_does_not_double_count_one_slot(self):
        value = self.analyze([[(15, 'waiting', 0), (15, 'acquired', .5), (15, 'released', 1.5)],
            [(15, 'waiting', 0), (15, 'acquired', 1.25), (15, 'released', 3)]])
        self.assertEqual(sum(value['slot_busy_seconds']), 1)
        self.assertAlmostEqual(value['handoff_event_order_overlap_seconds'], .25)
