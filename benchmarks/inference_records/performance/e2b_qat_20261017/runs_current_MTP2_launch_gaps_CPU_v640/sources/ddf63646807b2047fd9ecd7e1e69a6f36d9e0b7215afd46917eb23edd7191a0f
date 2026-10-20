import sqlite3
from pathlib import Path
import tempfile
import unittest

from inference_adk_qat_nsys_gaps import readout


class NsysGapTests(unittest.TestCase):
    def fixture(self, path):
        db = sqlite3.connect(path)
        db.executescript('''
            create table StringIds(id integer,value text);
            insert into StringIds values(1,'cudaGraphLaunch');
            create table TARGET_INFO_CUDA_DEVICE(gpuId integer,uuid text);
            insert into TARGET_INFO_CUDA_DEVICE values(0,'selected-uuid');
            create table CUPTI_ACTIVITY_KIND_RUNTIME(start integer,end integer,globalTid integer,correlationId integer,nameId integer);
            create table CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start integer,end integer,deviceId integer,globalPid integer,correlationId integer);
            create table CUPTI_ACTIVITY_KIND_MEMCPY(start integer,end integer,deviceId integer,globalPid integer,correlationId integer);
            create table ANALYSIS_DETAILS(startTime integer,duration integer,stopTime integer);
            insert into ANALYSIS_DETAILS values(10000,10000,20000);
            create table TARGET_INFO_SESSION_START_TIME(systemClockNs integer);
            insert into TARGET_INFO_SESSION_START_TIME values(10000);
        ''')
        pid = (1 << 48) + (31 << 24)
        # Two processes reuse correlation2; only the matching process is eligible.
        db.executemany('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(?,?,?,?,1)',
            [(0, 100, pid+31, 1), (5000, 5100, pid+31, 2),
             (1000, 1100, pid+(1 << 24)+32, 2)])
        db.executemany('insert into CUPTI_ACTIVITY_KIND_GRAPH_TRACE values(?,?,?,?,?)',
            [(1000, 3000, 0, pid, 1), (6000, 8000, 0, pid, 2)])
        db.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(2000,4000,0,?,99)', (pid,))
        db.commit()
        return db, pid

    def test_graph_copy_union_and_process_scoped_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trace.sqlite'
            db, _ = self.fixture(path)
            db.close()
            row = readout(path)['per_gpu'][0]
        self.assertEqual(row['activity_union_us'], 5)
        self.assertEqual(row['gap_us'], 2)
        self.assertEqual(row['submission_late_us'], 1)
        self.assertEqual(row['runtime_matched_count'], 2)

    def test_ambiguous_and_invalid_clock_pairs_receive_no_attribution(self):
        for duplicate, api_start in [(True, 5000), (False, 7000)]:
            with self.subTest(duplicate=duplicate), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'trace.sqlite'
                db, pid = self.fixture(path)
                if duplicate:
                    db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(5000,5100,?,2,1)', (pid+31,))
                else:
                    db.execute('update CUPTI_ACTIVITY_KIND_RUNTIME set start=?,end=? where globalTid=? and correlationId=2', (api_start, api_start+100, pid+31))
                db.commit(); db.close()
                row = readout(path)['per_gpu'][0]
                self.assertEqual(row['submission_late_us'], 0)
                self.assertEqual(row['invalid_launch_clock_pairs'], 0 if duplicate else 1)

    def test_negative_duration_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trace.sqlite'
            db, _ = self.fixture(path)
            db.execute('update CUPTI_ACTIVITY_KIND_MEMCPY set end=0')
            db.commit(); db.close()
            with self.assertRaisesRegex(ValueError, 'Negative'):
                readout(path)

    def test_historical_graphs_and_API_records_are_excluded_and_edges_are_clipped(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trace.sqlite'
            db, pid = self.fixture(path)
            db.executemany('insert into CUPTI_ACTIVITY_KIND_GRAPH_TRACE values(?,?,?,?,?)',
                [(-9000, -1000, 0, pid, 10), (12000, 14000, 0, pid, 11),
                 (-100, 2000, 0, pid, 12), (7000, 12000, 0, pid, 13)])
            db.execute('insert into CUPTI_ACTIVITY_KIND_RUNTIME values(-9000,-8000,?,2,1)', (pid+31,))
            db.commit(); db.close()
            result = readout(path)
        row = result['per_gpu'][0]
        self.assertEqual(row['span_us'], 10)
        self.assertEqual(row['activity_union_us'], 8)
        self.assertEqual(row['gap_us'], 2)
        self.assertEqual(row['submission_late_us'], 1)
        self.assertEqual(result['record_selection'], dict(API_records_outside_capture=1,
            activity_records_outside_capture=2, activity_records_clipped_at_capture_edges=2))


if __name__ == '__main__':
    unittest.main()
