"""Reuse bounded common600 only after backend10 is actually stopped; no app writes."""
import hashlib,re
from pathlib import Path
try:
    from .. import large_sft_GPU6_backend_window as window
except ImportError:
    import sys
    sys.path.insert(0,str(Path(__file__).absolute().parent.parent))
    import large_sft_GPU6_backend_window as window
legacy=Path(__file__).with_name('large_sft50_prepare_cache33_sustained_seed7_v1.py')


def source():
    data=legacy.read_bytes();assert hashlib.sha256(data).hexdigest()=='07dd9699bde7db8eab7d237f05930a2e2e221367ce4b4b860b99f613d92938c0'
    original=data.decode();changed=original
    seams=[
        ('large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v1','large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v2'),
        ('large-sft50-cache33-isolatedCPU-sustained-reader-seed7-20261020-v1','large-sft50-cache33-isolatedCPU-sustained-reader-seed7-20261020-v2'),
        ('large_sft_fresh_cache33_sustained_run as worker','large_sft_fresh_cache33_service_isolated_run as worker'),
        ("archive=A/'research_sources'/Path(__file__).name","isolated_window=window.check()\narchive=A/'research_sources'/Path(__file__).name"),
        ('worker.partition(worker.QUEUE_CPUs,cpu);write(CPU,cpu)',
         "worker.partition(worker.QUEUE_CPUs,cpu);write(CPU,cpu)\nwindow_path=A/'cache33_service_window_v2.json';write(window_path,isolated_window)"),
        ('paths={archive,','paths={legacy,window_path,archive,'),
        ('current=status();owners=queue.sample(queue.LAB);memory=available();free=shutil.disk_usage(A).free',
         'window.check()\ncurrent=status();owners=queue.sample(queue.LAB);memory=available();free=shutil.disk_usage(A).free')]
    for before,after in seams:
        assert before in changed,before;changed=changed.replace(before,after)
    names=set(re.findall(r'cache33_sustained_seed7_[A-Za-z_]+_v1\.json',changed))|{'cache33_collector_CPU_isolation_v1.json'}
    for before in names:
        assert before in changed;changed=changed.replace(before,before.replace('_v1.json','_v2.json'))
    changed=changed.replace("cost=A/'cache33_sustained_seed7_cost_review_v2.json'",
        "why+=' PreviousisolatedCPUattemptfailedbeforeameasuredupdateonGPU0unexpectedgraphicsownerPID7872. Thisentryrequiresbackend10disabledandport7006closedbothbeforepreparationandatactualGPUadmission. Applicationpause/restoreisexternalandrequiresuserapproval;thisentrymakesnoapplicationwrites. Originalcollectorguardsremain. '\ncost=A/'cache33_sustained_seed7_cost_review_v2.json'",1)
    return changed


if __name__=='__main__':exec(compile(source(),__file__+':same_common600_external_isolation_window','exec'),globals())
