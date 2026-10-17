import ast,json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from admission import require_closed_onepass
from trace_audit import audit
class Tests(unittest.TestCase):
    def test_unclosed_receipt_never_reads_worker(self):
        with tempfile.TemporaryDirectory() as d:
            receipt=Path(d)/'receipt.json';receipt.write_text('{}')
            with self.assertRaisesRegex(ValueError,'not terminal'):require_closed_onepass({'onepass_queue_receipt':str(receipt),'onepass_closed_audit':'DOES_NOT_EXIST'})
            with self.assertRaisesRegex(ValueError,'not terminal'):audit(receipt,'DOES_NOT_EXIST','DOES_NOT_EXIST','DOES_NOT_EXIST')
    def test_closed_failure_cannot_promote(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            receipt=Path(d)/'receipt.json';receipt.write_text('{"finished_utc":"closed"}')
            report=Path(d)/'audit.json';report.write_text('{"short_model_milestone_passed":false}')
            with self.assertRaisesRegex(ValueError,'prerequisite failed'):require_closed_onepass({'onepass_queue_receipt':str(receipt),'onepass_closed_audit':str(report),'onepass_closed_audit_sha256':hashlib.sha256(report.read_bytes()).hexdigest()})
    def test_external_parser_fixture_only(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);receipt=root/'receipt.json';receipt.write_text('{"finished_utc":"closed"}')
            result=root/'resident_result.json';result.write_text(json.dumps({'host_model_launches':1,'token_ids':[2]*334+[1],'completed_model_steps':334,'device_END_trace':[[1000+i*10,i,200+i,2 if i<334 else 1] for i in range(335)]}))
            (root/'completion.json').write_text('{"completed":true,"tokens_exact":335}')
            host=root/'host.json';host.write_text('{"host_launches":1}')
            database=root/'fixture.sqlite';db=sqlite3.connect(database);db.executescript('CREATE TABLE StringIds(id INTEGER,value TEXT); CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,deviceId INTEGER,streamId INTEGER,globalPid INTEGER,demangledName INTEGER);');db.executemany('INSERT INTO StringIds VALUES (?,?)',[(1,'void mirage::runtime::persistent_kernel(...)'),(2,'void mirage::runtime::scheduler_kernel(...)')]);db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?)',[(100,5000,0,1,123,1),(90,5010,0,2,123,2)]);db.commit();db.close()
            self.assertTrue(audit(receipt,database,result,host)['passed'])
            (root/'failure.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'partial/failed'):audit(receipt,database,result,host)
    def test_factory_disables_legacy_profiler(self):
        text=Path(__file__).with_name('resident_factory.py').read_text();ast.parse(text)
        self.assertIn('profiler=None',text);self.assertNotIn('profiler=torch.zeros',text);self.assertNotIn('def run_onepass(',text)
        self.assertIn("(96,4,0,True)",text)
    def test_capture_is_actual_call_through_sync(self):
        text=Path(__file__).with_name('runner.py').read_text();ast.parse(text)
        self.assertLess(text.index('torch.cuda.profiler.start()'),text.index('self.runtime(default_stream=default_stream)'))
        self.assertLess(text.index('default_stream.synchronize()'),text.index('torch.cuda.profiler.stop()'))
        self.assertIn('QUARANTINE.append((bundle,bridge,error))',text)
if __name__=='__main__':unittest.main()
