"""Read-only proposal for a graceful backend10 pause; no application writes/signals."""
from datetime import datetime,timezone
import hashlib,json,re
from pathlib import Path
from urllib.request import urlopen
R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
owner=Path('/proc/7872');assert owner.exists()
command=owner.joinpath('cmdline').read_bytes().split(b'\0');assert b'--port' in command and command[command.index(b'--port')+1]==b'7006'
env=dict(value.split(b'=',1) for value in (owner/'environ').read_bytes().split(b'\0') if b'=' in value)
assert env[b'CUDA_VISIBLE_DEVICES']==b'6'
start_ticks=(owner/'stat').read_text().rsplit(')',1)[1].split()[19]
config=Path('/wdc/luxe/SwarmUI/Data/Backends.fds');text=config.read_text()
match=re.search(r'(?ms)^10:\n(.*?)(?=^\d+:\n|\Z)',text);assert match
block=match.group(1)
assert '\ttype: comfyui_selfstart' in block and '\tenabled: true' in block and '\t\tGPU_ID: 6' in block and '--port 7006' in block
API=Path('/wdc/luxe/SwarmUI/src/WebAPI/BackendAPI.cs');code=API.read_text()
start=code.index('public static async Task<JObject> ToggleBackend(');end=code.index('\n    [API.APIDescription',start)
toggle=code[start:end]
assert 'while (backend.CheckIsInUse)' in toggle and 'await backend.Backend.DoShutdownNow();' in toggle and 'Program.Backends.BackendsToInit.Enqueue(backend);' in toggle
with urlopen('http://127.0.0.1:7006/queue',timeout=5) as response:queue=json.load(response)
proposal=dict(schema='large_sft_GPU6_backend_isolation_proposal_v1',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),executed=False,
    approval_required=True,reason='Repository AGENTS.md explicitly excludes physicalGPU6 and unrelated services. This application change needs explicit user authorization.',
    instructions=ref(R/'AGENTS.md'),instruction_quote='Physical GPU6 and unrelated services are excluded.',
    target=dict(SwarmUI_backend_id=10,physical_GPU=6,ComfyUI_port=7006,PID=7872,start_ticks=start_ticks,managed_by='SwarmUI',original_enabled=True),
    current_queue_counts={key:len(queue.get(key,[])) for key in ('queue_running','queue_pending')},
    application_source=ref(API),backend_config_identity=ref(config),target_config_block_sha256=hashlib.sha256(block.encode()).hexdigest(),
    proposed_disable=dict(method='POST',url='http://127.0.0.1:7801/API/ToggleBackend',payload=dict(backend_id=10,enabled=False),session_id_handling='Obtain/use in memory only after approval; never log or save session tokens'),
    active_workflow_policy='Application API stops assigning new work and waits for backend.CheckIsInUse to clear before shutdown; do not interrupt the current workflow.',
    benchmark_scope='One controlled GPU0-5 common600 attempt, original1220worker/1280controller/1310queue bounds and all strict owner/counter gates. Keep FIFO; coordinate the temporary pause with actual GPU admission.',
    proposed_restore=dict(method='POST',url='http://127.0.0.1:7801/API/ToggleBackend',payload=dict(backend_id=10,enabled=True)),
    restoration_policy='Re-enable this same backend after benchmark success/failure and verify it restarts; prepare an independent restoration watcher before disabling.',
    broad_systemd_unit_stop_permitted=False,graphics_owner_whitelist_change_permitted=False,signals_sent=False,application_changes_made=False,
    existing_failed_runs=['large-sft50-async-sustained-seed7-20261020-v1','large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v1'],
    MFU_qualified=False,training_quality_qualified=False)
output=A/'GPU6_backend_isolation_proposal_v1.json'
with output.open('x') as file:file.write(json.dumps(proposal,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(proposal=ref(output),backend_id=10,physical_GPU=6,queue_counts=proposal['current_queue_counts'],executed=False)))
