from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import inference_adk_31b_decode_trace as trace


class Trace(unittest.TestCase):
    def test_docker_wrapper_preserves_native_payload_gpu_and_readonly_mounts(self):
        command=['docker','run','--gpus','pinned','-e','CUDA_VISIBLE_DEVICES=UUIDS','-v','weights:/model:ro','--entrypoint','python3','frozen-image','/reproduction/runtime.py','serve']
        wrapped=trace.wrap_docker(command,'/a path/nsys');self.assertEqual(wrapped[:8],command[:8]);self.assertIn('/a path/nsys:/nsys:ro',wrapped)
        self.assertEqual(wrapped[-3:],['python3','/reproduction/runtime.py','serve']);self.assertIn('--capture-range-end=repeat:1:async',wrapped);self.assertIn('--cuda-graph-trace=node',wrapped)
        with self.assertRaises(ValueError):trace.wrap_docker(command[:-1],'/nsys')

    def test_capture_once_after_warmup_before_parallel_measured_payloads(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'cuda_trace').mkdir();mode=root/'request_pipeline_mode.json';calls=[]
            def base(port,route,payload=None):calls.append((route,payload));return payload
            wrapper=trace.CapturePost(base,root);mode.write_text(json.dumps(dict(phase='native_before')));wrapper(0,'v1/completions',dict(warmup=True))
            mode.write_text(json.dumps(dict(phase='isolated6')));wrapper(0,'v1/completions',dict(warmup=True))
            with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(lambda i:wrapper(0,'v1/completions',dict(index=i)),range(18)))
            mode.write_text(json.dumps(dict(phase='native_after')));wrapper(0,'v1/completions',dict(warmup=True));wrapper(0,'v1/completions',dict(index=0))
            self.assertEqual([r for r,p in calls].count('start_profile'),1);self.assertEqual([r for r,p in calls].count('stop_profile'),1)
            self.assertEqual(calls[2][0],'start_profile');self.assertEqual(sorted(p['index'] for r,p in calls[:-1] if r=='v1/completions' and 'index' in p),list(range(18)))

    def test_export_requires_a_real_nonempty_kernel_table(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);db=root/'decode1.sqlite';(root/'decode1.nsys-rep').write_bytes(b'fixture')
            with sqlite3.connect(db) as c:c.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER)');c.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(1)')
            self.assertEqual(trace.wait_for_exports(root,.1)['kernel_events'],1)


if __name__=='__main__':unittest.main()
