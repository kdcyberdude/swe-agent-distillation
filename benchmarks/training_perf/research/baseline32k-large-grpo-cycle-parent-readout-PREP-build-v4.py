"""Held original CPU plans for the corrected actual-parent receipt route."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    reader = HERE/'baseline32k-large-grpo-cycle-parent-readout-v4.py'
    outputs = {}
    for mode in ('audit','chunk','join'):
        prior = HERE/('baseline32k-large-grpo-cycle-parent-readout-'+mode+'-PREP-v3.json')
        value = json.loads(prior.read_text())
        sources = {**value['source_sha256'],str(prior):sha(prior),str(reader):sha(reader),
            str(Path(__file__).resolve()):sha(__file__)}
        value.update(reader=dict(path=str(reader),sha256=sha(reader)),
            command=['/usr/bin/python3',str(reader),'--run','--mode',mode,'--epoch','0',
                '--plan','{root_actual_earned_CPU_AP}','--output','{root_actual_append_only_CPU_output}'],
            source_sha256=dict(sorted(sources.items())))
        output = HERE/('baseline32k-large-grpo-cycle-parent-readout-'+mode+'-PREP-v4.json')
        with output.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
        outputs[mode] = dict(path=str(output),sha256=sha(output))
    print(json.dumps(dict(default_off=True,held_CPU_preparations=outputs,
        GPU_framework_calls=0,actual_v3_audit_inputs_unchanged=True)))
