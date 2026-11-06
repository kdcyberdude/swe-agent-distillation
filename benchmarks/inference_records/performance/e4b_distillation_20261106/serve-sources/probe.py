import json,sys,time,traceback
from pathlib import Path
from urllib.request import Request,urlopen
sys.path.insert(0,'/reproduction')
import runtime
from adk_submission import validate_directory,discover_adapters
from swegemma.config import build_submission_limits
work=Path('/kaggle/working')
report={'status':'running','protected_tasks_loaded':0,'started':time.time()}
server=None
log_handle=None
try:
 runtime.setup_environment()
 validate_directory(work/'submission',limits=build_submission_limits()[0])
 report['submission_validation']='passed'
 config=json.loads((work/'config.json').read_text())
 server,adapters=runtime.server_objects(config)
 report['adapters']={name:{'rank':info.rank,'path':str(info.path)} for name,info in adapters.adapters.items()}
 report['command']=server.build_cmd()
 (work/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 # Keep a descriptor even if the official failure cleanup unlinks the log.
 log_handle=Path(server.log_path).open('w+b')
 server.start()
 with urlopen('http://127.0.0.1:8000/v1/models',timeout=30) as response:report['models']=json.load(response)
 report['generations']=[]
 for model in [config['model'],'distilled']:
  payload={'model':model,'messages':[{'role':'user','content':'In Python, what does len([1, 2, 3]) return? Reply with the number.'}],'temperature':0,'max_tokens':32,'chat_template_kwargs':{'enable_thinking':False}}
  request=Request('http://127.0.0.1:8000/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
  with urlopen(request,timeout=120) as response:result=json.load(response)
  report['generations'].append({'request':payload,'response':result})
 report['status']='complete'
except BaseException as error:
 report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
 raise
finally:
 if server:server.stop()
 if log_handle:
  log_handle.seek(0)
  (work/'vllm.log').write_bytes(log_handle.read())
  log_handle.close()
 report['elapsed_seconds']=time.time()-report['started']
 (work/'report.json').write_text(json.dumps(report,indent=2)+'\n')
