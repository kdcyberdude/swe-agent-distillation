"""Cheap receipt-only poll/closed forwarding tests, no worker/artifact execution."""
import json,subprocess,tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import queued_audit as q
class Clock:
    def __init__(self):self.now=0;self.sleeps=[]
    def __call__(self):return self.now
    def sleep(self,n):self.sleeps.append(n);self.now+=n
class QueueAdapter(unittest.TestCase):
    def test_only_parent_receipt_polled_with_bounded_wait(self):
        clock=Clock();reads=[];receipt=Path('/fixture/parent/receipt.json')
        def read(path):
            reads.append(path)
            if len(reads)==1:raise FileNotFoundError('fixture')
            return '{' if len(reads)==2 else '{}'
        result=q.wait_for_terminal(receipt,timeout=2,interval=1,clock=clock,sleep=clock.sleep,read=read)
        self.assertFalse(result['terminal']);self.assertEqual(reads,[receipt]*3);self.assertEqual(clock.sleeps,[1,1])
    def test_failed_terminal_is_forwardable(self):
        clock=Clock();r=q.wait_for_terminal(Path('/fixture/receipt'),timeout=1,clock=clock,sleep=clock.sleep,read=lambda p:json.dumps({'finished_utc':'fixture-time','exit_code':-15,'label':'fixture','timed_out':True}))
        self.assertTrue(r['terminal']);self.assertEqual(r['receipt']['exit_code'],-15);self.assertEqual(clock.sleeps,[])
    def args(self,root):
        return SimpleNamespace(output_dir=root/'adapter',auditor=q.AUDITOR,auditor_sha256=q.AUDITOR_SHA,parent_receipt=root/'parent_receipt.json',parent_label='fixture',input_dir=root/'NONEXISTENT_WORKER',spec=root/'NONEXISTENT_SPEC',spec_sha256='fixture',wait_seconds=1,poll_interval=1,audit_seconds=120)
    def test_unclosed_parent_never_starts_audit_or_reads_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            args=self.args(Path(directory));called=[]
            result=q.run(args,wait=lambda *a,**k:{'terminal':False,'poll_attempts':2,'wait_seconds':1},execute=lambda *a,**k:called.append(a))
            self.assertEqual(result,3);self.assertEqual(called,[])
            failure=json.loads((args.output_dir/'failure.json').read_text());self.assertFalse(failure['worker_artifacts_read'])
    def test_closed_failure_forwards_exact_pinned_command_once(self):
        with tempfile.TemporaryDirectory() as directory:
            args=self.args(Path(directory));called=[]
            def execute(command,**kwargs):
                called.append((command,kwargs));Path(command[-1]).write_text('{"fixture_only":true}')
                return subprocess.CompletedProcess(command,1,'fixture stdout','fixture stderr')
            result=q.run(args,wait=lambda *a,**k:{'terminal':True,'receipt':{'label':'fixture','exit_code':1}},execute=execute)
            self.assertEqual(result,1);self.assertEqual(len(called),1)
            command,kwargs=called[0];self.assertEqual(command[2],str(q.AUDITOR));self.assertIn(str(args.spec),command);self.assertIn(str(args.input_dir),command)
            self.assertEqual(kwargs['timeout'],120);self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'],'')
            self.assertFalse(json.loads((args.output_dir/'completion.json').read_text())['GPU_successor'])
    def test_wrong_parent_label_does_not_read_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            args=self.args(Path(directory));called=[]
            result=q.run(args,wait=lambda *a,**k:{'terminal':True,'receipt':{'label':'foreign','exit_code':0}},execute=lambda *a,**k:called.append(a))
            self.assertEqual(result,4);self.assertEqual(called,[])
    def test_missing_audit_result_is_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            args=self.args(Path(directory))
            result=q.run(args,wait=lambda *a,**k:{'terminal':True,'receipt':{'label':'fixture','exit_code':0}},execute=lambda command,**kw:subprocess.CompletedProcess(command,0,'',''))
            self.assertEqual(result,6);self.assertTrue((args.output_dir/'failure.json').is_file())
    def test_audit_timeout_retains_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            args=self.args(Path(directory))
            def execute(command,**kw):raise subprocess.TimeoutExpired(command,120,output=b'partial',stderr=b'failed')
            result=q.run(args,wait=lambda *a,**k:{'terminal':True,'receipt':{'label':'fixture','exit_code':0}},execute=execute)
            self.assertEqual(result,5);self.assertEqual((args.output_dir/'audit.stdout.txt').read_text(),'partial')
    def test_wait_bounds_rejected(self):
        for timeout,interval in ((721,1),(1,2),(1,0)):
            with self.assertRaises(ValueError):q.wait_for_terminal(Path('/fixture'),timeout=timeout,interval=interval)
if __name__=='__main__':unittest.main()
