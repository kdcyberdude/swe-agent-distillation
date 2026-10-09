"""Append-only installed Torch build-version correction; all arithmetic unchanged."""
import ast
import copy
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(HERE))
import e2b_global_triangular_qk_operation_resume_20261008_v1 as original
require,sha,write=original.require,original.sha,original.write
STEM='e2b_global_triangular_qk_'
OLD=HERE/(STEM+'preparation_resume_20261008_v1.json')
OLD_MF=HERE/(STEM+'manifest_preparation_resume_20261008_v1.json')
OLD_WORKER=HERE/(STEM+'operation_resume_20261008_v1.py')
WORKER=HERE/(STEM+'operation_resume_20261008_v2.py')
PREP=HERE/(STEM+'preparation_resume_20261008_v2.json')
PROOF=HERE/(STEM+'version_source_proof_resume_20261008_v2.json')
MF=HERE/(STEM+'manifest_preparation_resume_20261008_v2.json')
GUIDE=HERE/(STEM+'root_admission_guide_resume_20261008_v2.json')
AP=HERE/(STEM+'admitted_plan_resume_20261008_v2.json')


def read(path):return json.loads(Path(path).read_text())


def ref(path):return dict(path=str(path),sha256=sha(path))


def prepare():
    began=time.monotonic();require(os.environ.get('CUDA_VISIBLE_DEVICES','')=='' and os.sched_getaffinity(0)=={44},'Source-only emptyCUDA CPU44 required')
    require(all(not p.exists() for p in (WORKER,PREP,PROOF,MF,GUIDE)),'New immutable v2 outputs required')
    prep=read(OLD);mf=read(OLD_MF)
    before=OLD_WORKER.read_text();old=STEM+'preparation_resume_20261008_v1.json';new=STEM+'preparation_resume_20261008_v2.json'
    require(before.count(old)==1,'Unique admitted-preparation basename seam required')
    after=before.replace(old,new);require(after.replace(new,old)==before,'Whole worker source inverse differs')
    compile(after,str(WORKER),'exec')
    with WORKER.open('x') as stream:stream.write(after)
    version_file=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/version.py'
    tree=ast.parse(version_file.read_text())
    actual=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='__version__' for x in n.targets))
    require(actual=='2.13.0+cu130' and prep['vendor_versions']['torch']=='2.13.0'
            and prep['source_sha256'][str(version_file)]==sha(version_file),'Exact installed version source and old mechanical mismatch required')
    proof=dict(status='APPEND_ONLY_TORCH_BUILD_VERSION_SOURCE_PROOF_PASS',old_preparation=ref(OLD),old_manifest=ref(OLD_MF),
        old_worker=ref(OLD_WORKER),new_worker=ref(WORKER),installed_version_source=ref(version_file),
        old_distribution_version=prep['vendor_versions']['torch'],actual_installed_Torch_build_version=actual,
        worker_source_inverse_exact=True,worker_source_change='Only PREP JSON basename v1 to v2; arithmetic, guards, flags, sources, timing and strict metrics unchanged.',
        version_guard='Runtime Torch full build version must equal installed version.py literal prospectively pinned before dispatch. Original Torch git commit guard remains.',
        owner_import_closure_pins={p:h for p,h in prep['source_sha256'].items() if Path(p).name in ('run.py','gpu_queue.py','e2b_actor_density_v1.py','e2b_owner_snapshot_v2.py')},
        original_source_and_tile_domain_proof=ref(HERE/(STEM+'source_proof_resume_20261008_v1.json')),
        source_framework_or_fixture_payload_imports=0,
        CPU=dict(affinity=[44],math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,AS_cap_bytes=128*2**20))
    require(len(proof['owner_import_closure_pins'])==4,'Actual original owner/helper transitive import closure required')
    write(PROOF,proof)
    updated=copy.deepcopy(prep);updated.update(schema='e2b_global_triangular_QK_preparation_v2',worker=str(WORKER),worker_sha256=sha(WORKER))
    updated['vendor_versions']['torch']=actual
    updated['source_sha256'].update({str(WORKER):sha(WORKER),str(Path(__file__).resolve()):sha(__file__),str(OLD):sha(OLD),str(OLD_MF):sha(OLD_MF),str(PROOF):sha(PROOF)})
    protected={k:v for k,v in updated.items() if k not in ('schema','worker','worker_sha256','vendor_versions','source_sha256')}
    require(protected=={k:v for k,v in prep.items() if k not in ('schema','worker','worker_sha256','vendor_versions','source_sha256')}
            and {k:v for k,v in updated['vendor_versions'].items() if k!='torch'}=={k:v for k,v in prep['vendor_versions'].items() if k!='torch'},
            'Original fixture/numerical/resource/other vendor contracts changed')
    write(PREP,updated)
    mf.update(label='e2b_global_triangular_QK_retained_operation_resume_20261008_gpu1_v2',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(WORKER),'--run','--plan',str(AP),'--output','{output}'],
        source_sha256={**updated['source_sha256'],str(PREP):sha(PREP)})
    write(MF,mf)
    guide=dict(status='HELD_ROOT_ADMISSION_AFTER_CONTROLLED_PAIR_REQUIRED',preparation=ref(PREP),manifest=ref(MF),proof=ref(PROOF),
        proposed_AP=str(AP),source_formula='AP sources are prepared sources plus v2prep/MF/rootreview pins; AP never selfpins. Queue MF sources equal final AP sources plus AP path/SHA.',
        root_authority='Set only default_off=False/dispatch_allowed=True/hold_reason=None, add root_source_admission path/SHA (one allowed new plan field). Keep all other protected fields.',
        source_cost_bytes=sum(Path(p).stat().st_size for p in mf['source_sha256']),
        fixture_payload_bytes_read_or_hashed=0,queue_or_GPU_dispatch=False)
    write(GUIDE,guide)
    require(not any(n in sys.modules for n in ('torch','numpy','triton','safetensors')),'Source preparation imported framework')
    print(json.dumps(dict(preparation=ref(PREP),manifest=ref(MF),proof=ref(PROOF),guide=ref(GUIDE),
        source_count=len(updated['source_sha256']),prospective_archive_bytes=guide['source_cost_bytes'],
        CPU_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))


if __name__=='__main__':prepare()
