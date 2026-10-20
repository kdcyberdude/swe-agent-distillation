"""Guard graph identity, interval boundaries and diagnostic attribution."""
import sqlite3
from pathlib import Path
import tempfile
import unittest

from inference_adk_qat_nsys_nodes import GEOMETRY,readout


class NodeTrace(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'trace.sqlite'
        with sqlite3.connect(self.path) as db:
            db.executescript('''
create table StringIds(id integer,value text);
insert into StringIds values(1,'void marlin::Marlin<float>'),(2,'kernel_unified_attention');
create table ANALYSIS_DETAILS(startTime integer,stopTime integer,duration integer);
insert into ANALYSIS_DETAILS values(1000,1100,100);
create table TARGET_INFO_SESSION_START_TIME(systemClockNs integer,utcEpochNs integer);
insert into TARGET_INFO_SESSION_START_TIME values(1000,5000);
create table TARGET_INFO_CUDA_DEVICE(gpuId integer,uuid text);
insert into TARGET_INFO_CUDA_DEVICE values(0,'exact-uuid');
create table CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start integer,end integer,deviceId integer);
create table CUPTI_ACTIVITY_KIND_MEMCPY(start integer,end integer,deviceId integer);
''')
            columns = 'start integer,end integer,deviceId integer,demangledName integer,globalPid integer,graphId integer,graphNodeId integer,'
            db.execute('create table CUPTI_ACTIVITY_KIND_KERNEL('+columns+','.join(name+' integer' for name in GEOMETRY)+')')
        self.kernel(10,30,graph=7,node=8)
        self.kernel(20,40,graph=7,node=9)
        self.kernel(40,50,graph=0,node=0,name=2)

    def kernel(self,start,end,graph=7,node=8,name=1,device=0):
        with sqlite3.connect(self.path) as db:
            values = (start,end,device,name,123,graph,node,2,1,1,128,1,1,200,0,98304,64)
            db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values('+','.join('?' for _ in values)+')',values)

    def test_overlapping_nodes_and_geometry_do_not_double_count_union(self):
        d=readout(self.path);r=d['per_gpu'][0]
        self.assertEqual(r['kernel_launch_kinds'],dict(graph=2,non_graph=1))
        self.assertAlmostEqual(r['kernel_union_ms'],40/1e6)
        self.assertAlmostEqual(r['summed_named_kernel_ms'],50/1e6)
        self.assertAlmostEqual(r['graph_node_kernel_union_ms'],30/1e6)
        self.assertEqual(r['top_specializations'][0]['geometry']['dynamicSharedMemory'],98304)
        self.assertEqual(r['uuid'],'exact-uuid')

    def test_capture_edges_and_copy_overlap_are_clipped(self):
        self.kernel(-10,5);self.kernel(100,120)
        with sqlite3.connect(self.path) as db:
            db.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(25,60,0)')
        d=readout(self.path);r=d['per_gpu'][0]
        self.assertEqual(d['record_selection']['clipped_at_capture_edges'],1)
        self.assertEqual(d['record_selection']['outside_capture'],1)
        self.assertAlmostEqual(r['activity_union_ms'],55/1e6)
        self.assertLess(r['activity_union_ms'],r['kernel_union_ms']+r['copy_memset_union_ms'])

    def test_whole_graph_export_is_rejected_as_node_capture(self):
        with sqlite3.connect(self.path) as db:db.execute('insert into CUPTI_ACTIVITY_KIND_GRAPH_TRACE values(0,80,0)')
        with self.assertRaisesRegex(ValueError,'Whole-graph'):readout(self.path)

    def test_missing_node_evidence_cannot_pass_from_schema_alone(self):
        with sqlite3.connect(self.path) as db:db.execute('update CUPTI_ACTIVITY_KIND_KERNEL set graphId=0,graphNodeId=0')
        with self.assertRaisesRegex(ValueError,'No recorded'):readout(self.path)

    def test_unknown_gpu_and_negative_activity_are_rejected(self):
        self.kernel(70,80,device=1)
        with self.assertRaisesRegex(ValueError,'UUID'):readout(self.path)
        with sqlite3.connect(self.path) as db:db.execute('delete from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=1')
        self.kernel(90,80)
        with self.assertRaisesRegex(ValueError,'Negative'):readout(self.path)

    def test_ambiguous_host_correlations_cannot_create_gap_attribution(self):
        original=readout(self.path)['per_gpu']
        with sqlite3.connect(self.path) as db:
            db.executescript('create table CUPTI_ACTIVITY_KIND_RUNTIME(start integer,end integer,globalTid integer,correlationId integer);insert into CUPTI_ACTIVITY_KIND_RUNTIME values(-1000,-900,123,1),(9999,10000,456,1);')
        self.assertEqual(readout(self.path)['per_gpu'],original)
        self.assertFalse(any('gap' in key for key in original[0]))

    def test_partial_identity_remains_visible(self):
        self.kernel(60,70,graph=7,node=None)
        self.assertEqual(readout(self.path)['per_gpu'][0]['kernel_launch_kinds']['partial_or_missing_identity'],1)

    def test_capture_clock_and_uuid_inconsistency_are_rejected(self):
        with sqlite3.connect(self.path) as db:db.execute('update ANALYSIS_DETAILS set duration=99')
        with self.assertRaisesRegex(ValueError,'capture interval'):readout(self.path)
        with sqlite3.connect(self.path) as db:
            db.execute('update ANALYSIS_DETAILS set duration=100')
            db.execute("insert into TARGET_INFO_CUDA_DEVICE values(0,'other-uuid')")
        with self.assertRaisesRegex(ValueError,'UUID'):readout(self.path)


if __name__ == '__main__':unittest.main()
