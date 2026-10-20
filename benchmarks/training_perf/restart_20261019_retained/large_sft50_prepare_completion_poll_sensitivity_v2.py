"""Use the project alias for the unchanged retained trace in queue source pins."""
import hashlib
from pathlib import Path
legacy=Path(__file__).with_name('large_sft50_prepare_completion_poll_sensitivity_v1.py')


def source():
    data=legacy.read_bytes();assert hashlib.sha256(data).hexdigest()=='4cfdf5b78a5745bad0762263c446802c7b17fbf5c65148a499cef51f78ecdc13'
    original=data.decode();changed=original
    seams=[('20261020-v1','20261020-v2'),('completion_poll_sensitivity_cost_v1.json','completion_poll_sensitivity_cost_v2.json'),
        ("trace=Path(read(traffic)['trace']['path'])","trace=Path(read(traffic)['trace']['path']);trace=A/trace.resolve().relative_to(A.resolve())"),
        ('paths={archive,','paths={legacy,archive,')]
    for before,after in seams:
        assert before in changed;changed=changed.replace(before,after)
    return changed


if __name__=='__main__':exec(compile(source(),__file__+':same_trace_bytes_project_source_alias','exec'),globals())
