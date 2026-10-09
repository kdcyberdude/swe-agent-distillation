"""Queue-local provenance aliases; unchanged frozen softmax GPU operation."""
from pathlib import Path

import e2b_softmax_resource_probe_resume_20261008 as basis

HERE=Path(__file__).resolve().parent
ORIGINAL_EXECUTE=basis.execute
basis.PREP=HERE/'e2b_softmax_resource_preparation_v3.json'
basis.ADMITTED=HERE/'e2b_softmax_resource_admitted_plan_v3.json'


def execute(plan,output):
    prepared=basis.read(basis.PREP)
    for name in ('native_library','candidate_library','compile_receipt','fixture'):
        basis.require(plan[name]==prepared[name],'Unchanged earned library/retained input required')
    for original,pin in plan['external_source_archive'].items():
        path=Path(pin['path'])
        basis.require(Path(original).is_absolute() and path.is_relative_to(HERE/'e2b_softmax_resource_provenance_resume_20261008')
            and path.is_file() and not path.is_symlink() and plan['source_sha256'][str(path)]==pin['sha256'],'Exact project-local original provenance alias required')
        basis.pinned(pin)
    return ORIGINAL_EXECUTE(plan,output)


basis.execute=execute


if __name__=='__main__':basis.main()
