"""Synthetic protocol checks only; no worker artifacts or GPU evidence."""
import json,subprocess,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import queued_audit as q
class Adapter(unittest.TestCase):
    def test_pin(self):self.assertEqual(q.sha(q.AUDITOR),q.AUDITOR_SHA)
    def test_no_terminal_no_worker(self):
        reads=[];ticks=iter([0,0,1,1]);r=q.wait_for_terminal(Path('/fixture/receipt'),timeout=1,clock=lambda:next(ticks),sleep=lambda _:None,read=lambda p:reads.append(p) or '{}')
        self.assertFalse(r['terminal']);self.assertEqual(set(reads),{Path('/fixture/receipt')})
    def test_failed_parent_forwards_v19(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=SimpleNamespace(output_dir=root/'out',auditor=q.AUDITOR,auditor_sha256=q.AUDITOR_SHA,parent_receipt=root/'receipt',parent_label='fixture',input_dir=root/'absent',spec=root/'absent-spec',spec_sha256='fixture',wait_seconds=1,poll_interval=1,audit_seconds=120);calls=[]
            def execute(cmd,**kw):
                calls.append(cmd);Path(cmd[-1]).write_text('{}');return subprocess.CompletedProcess(cmd,1,'','')
            self.assertEqual(q.run(a,wait=lambda *x,**k:{'terminal':True,'receipt':{'label':'fixture','exit_code':1}},execute=execute),1)
            self.assertEqual(calls[0][2],str(q.AUDITOR));self.assertFalse(json.loads((a.output_dir/'completion.json').read_text())['GPU_successor'])
if __name__=='__main__':unittest.main()
