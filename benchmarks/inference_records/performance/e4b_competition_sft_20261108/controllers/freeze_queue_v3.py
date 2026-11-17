"""Freeze the reviewed screen sources and quiet GPU queue without starting inference."""
import hashlib,json,shutil,subprocess
from pathlib import Path
root=Path('/alex/gemma_swe_artifacts/e4b_competition_sft_20261108')
prepare=(root/'prepare_queue.py').read_text().replace('v2','v3')
exec(compile(prepare,str(root/'prepare_queue.py')+'[v3]','exec'))
sources=root/'sources-screen-v3'
shutil.copyfile(root/'actor_acceptance_probe.py',sources/'actor_acceptance_probe.py')
p=sources/'worker.py';text=p.read_text()
needle='    asyncio.run(replay.run(args))\n'
assert text.count(needle)==1
text=text.replace(needle,needle+"    from actor_acceptance_probe import run as probe_actor_requests\n    report['actor_request_validation']=asyncio.run(probe_actor_requests(work,replay.RECIPE))\n")
p.write_text(text)
pins={str(p.relative_to(sources)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.rglob('*') if p.is_file()}
(root/'source-pins-screen-v3.json').write_text(json.dumps(pins,indent=2)+'\n')
p=root/'queued-screen-v3.json';job=json.loads(p.read_text());job.update(source_pins=pins,legacy_launcher_index=5,observed_nvidia_index=0,
 logical_image_owner='ComfyUI main.py on port7000 also blocks admission even before its CUDA context appears',
 qualification='20 trace E4B summaries plus three real actor API acceptance streams, deliberately aborted; no tool commands execute')
p.write_text(json.dumps(job,indent=2)+'\n')
