import gc,json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0, '/repo/benchmarks/official_adk')
import fork_worker
ROOT=Path('/kaggle/working')

def initialize(index):
    import runtime
    config=json.loads((ROOT/'config.json').read_text())
    config['model_dir']='/model'
    server,_=runtime.server_objects(config)
    server.config.host='127.0.0.1'
    registry=server.create_model_registry(aliases={config['model']:config['model']},model_prefix='openai/',api_key='EMPTY')
    episode=ROOT/f'fixture-{index}';episode.mkdir(exist_ok=True)
    runtime.guard_output_budget(episode,32768)
    runtime.record_model_calls(episode)
    return registry

def snapshot(pid):
    rows=Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines()
    return {r.split(':')[0]:int(r.split()[1]) for r in rows[1:] if ':' in r}

if '--fresh' in sys.argv:
    index=int(sys.argv[-1]);fork_worker.preload();gc.enable();registry=initialize(index)
    (ROOT/f'fresh-{index}.ready').write_text(str(os.getpid()))
    while not (ROOT/'release-fresh').exists():time.sleep(.01)
    raise SystemExit(0)

count=8
fresh=[subprocess.Popen([sys.executable,__file__,'--fresh',str(i)]) for i in range(count)]
deadline=time.monotonic()+90
while not all((ROOT/f'fresh-{i}.ready').exists() for i in range(count)):
    if time.monotonic()>deadline or any(p.poll() is not None for p in fresh):raise RuntimeError('fresh control did not become ready')
    time.sleep(.05)
fresh_memory=[snapshot(p.pid) for p in fresh]
(ROOT/'release-fresh').touch()
assert all(p.wait(timeout=5)==0 for p in fresh)
runtime=fork_worker.preload()
from google.adk.models.lite_llm import LiteLLMClient
original=LiteLLMClient.acompletion
children=[]
for i in range(count):
    ready_r,ready_w=os.pipe();release_r,release_w=os.pipe()
    pid=os.fork()
    if pid==0:
        gc.enable();registry=initialize(i)
        os.write(ready_w,b'1');os.read(release_r,1);os._exit(0)
    os.close(ready_w);os.close(release_r);children.append((pid,ready_r,release_w))
for pid,ready_r,release_w in children:assert os.read(ready_r,1)==b'1'
fork_memory=[snapshot(os.getpid())]+[snapshot(pid) for pid,_,_ in children]
assert LiteLLMClient.acompletion is original
for pid,ready_r,release_w in children:
    os.write(release_w,b'1');os.close(release_w);os.close(ready_r)
    assert os.waitstatus_to_exitcode(os.waitpid(pid,0)[1])==0
result=dict(children=count,parent_threads=len(list(Path('/proc/self/task').iterdir())),torch_imported='torch' in sys.modules,
    fresh_PSS_kib=sum(r['Pss'] for r in fresh_memory),fork_including_parent_PSS_kib=sum(r['Pss'] for r in fork_memory),
    fresh_memory=fresh_memory,fork_memory=fork_memory,parent_client_unchanged=True,
    scope='CPU-only identical model registries and per-episode provider instrumentation. No inference, task quality or GPU timing claim.')
(ROOT/'preload_probe.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('fresh_memory','fork_memory')},indent=2))
