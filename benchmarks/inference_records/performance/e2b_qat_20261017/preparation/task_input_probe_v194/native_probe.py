import gc,hashlib,json,resource,time
from pathlib import Path
from swegemma.models import load_tasks
p=Path('/input/tasks.jsonl')
def memory():
 d={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/self/status').read_text().splitlines() if s.startswith(('VmRSS:','VmHWM:'))}
 return d
before=memory();start=time.process_time();task=next(t for t in load_tasks(p) if t.instance_id=='fastapi_5077');elapsed=time.process_time()-start;after=memory();gc.collect();collected=memory()
print(json.dumps(dict(task_number=21,instance_id=task.instance_id,input_bytes=p.stat().st_size,input_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),load_select_CPU_seconds=elapsed,before=before,after_select=after,after_collect=collected,task_field_count=len(task.__dataclass_fields__),scope='Native full-file task load followed by one selected immutable Task. No model, task evaluation, reference values or verifier data emitted.')))