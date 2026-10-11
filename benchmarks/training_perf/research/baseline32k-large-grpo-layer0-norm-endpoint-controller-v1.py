"""Original seven-FD collector, routed to the tiny physicalGPU1 norm endpoint."""
import inspect
from pathlib import Path
from types import FunctionType

HERE=Path(__file__).resolve().parent
worker=__import__('baseline32k-large-grpo-layer0-norm-endpoint-worker-v1')
old=__import__('baseline32k-large-attention-fused-op-numerical-controller-v1')
inverse=__import__('baseline32k-SFT600-observer-v1')
WORKER=worker.ENTRY
scope=dict(old.main.__globals__,worker=worker,WORKER=WORKER,__file__=__file__,__doc__=__doc__)
scope['root_identity']=FunctionType(old.root_identity.__code__,dict(old.root_identity.__globals__,worker=worker),'root_identity')
source=inspect.getsource(old.main)
start=source.index("            worker.require(receipt['passed'] is True")
end=source.index('            summary.update(passed=True,',start)
original_completion=source[start:end]
completion="""            worker.require(receipt['passed'] is True and receipt['PID']==process.pid
                and receipt['root_attempt']==plan['root_admission']['attempt_id']
                and receipt['GPU_UUID']==plan['GPU_UUIDs'][1] and receipt['physical_gpu']==1
                and receipt['fixture']==plan['fixture'] and receipt['execution']==worker.EXECUTION
                and receipt['completed_endpoint_labels']==list(worker.operation.ENDPOINTS),
                'Actual same-row three-endpoint execution under current seven-FD admission')
            result=receipt['endpoint_result']
            worker.require(Path(result['path'])==output/'norm-endpoints.json'
                and worker.sha(result['path'])==result['sha256'], 'Durable actual endpoint result')
"""
edits=[(original_completion,completion,1),("CUDA_VISIBLE_DEVICES=plan['GPU_UUIDs'][2]","CUDA_VISIBLE_DEVICES=plan['GPU_UUIDs'][1]",1),
    ("initial['gpus'][2]","initial['gpus'][1]",3),("snapshot['gpus'][2]","snapshot['gpus'][1]",1),
    ('rank==2','rank==1',1),('GPU2 matched actual full/tail global dK/dV contraction only','GPU1 retained layer0 norm endpoints only',1),
    ('peak_incremental_GPU2_MiB','peak_incremental_GPU1_MiB',1),
    ("diagnostic_screen_pass=receipt['diagnostic_screen_pass']","endpoint_screen_pass=receipt['endpoint_screen_pass']",1),
    ('110s controller lifetime','40s controller lifetime',1),('4GiB operation device-memory ceiling','2GiB operation device-memory ceiling',1),
    ('8GiB aggregate actual RSS','4GiB aggregate actual RSS',1)]
main=inverse.private(old.main,None,edits,globals_override=scope)
if __name__=='__main__':main()
