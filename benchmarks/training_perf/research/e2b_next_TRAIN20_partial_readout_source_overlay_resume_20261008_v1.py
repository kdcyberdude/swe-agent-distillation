"""Default-off strict partial reader with exact declared packet-source overlay."""
import ast
import copy
from pathlib import Path

import e2b_next_TRAIN20_readout_resume_20261008_v2 as original
import e2b_graph_cycle_resume_pending5_collector_readout_resume_20261008 as admission_basis

require,sha = original.worker.require,original.worker.sha
ORIGINAL_SHA = 'ed3855b5d1a107e015b5022a15213902e9dd8d18f408c13e2791945bc7e231f5'
BASIS_SHA = '431763afd994c7a20efb9b0662548ec54104c62daf3094624c10f0e195b1337f'


def source_closed_packet(prep,executed):
    require(prep['packet']['source_sha256'] == prep['source_sha256'],'Prepared packet source map differs from prepared closure')
    require(all(executed['source_sha256'].get(p) == h for p,h in prep['source_sha256'].items()),'A prepared source pin was changed or omitted')
    require(executed['packet']['source_sha256'] == executed['source_sha256'],'Actual packet source map differs from actual closure')
    expected = copy.deepcopy(prep['packet'])
    expected['source_sha256'] = executed['source_sha256']
    return executed['packet'] == expected


def admitted_source():
    require(sha(original.__file__) == ORIGINAL_SHA and sha(admission_basis.__file__) == BASIS_SHA,'Frozen strict reader/admission source changed')
    source = Path(admission_basis.__file__).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name == 'admitted')
    before = ast.get_source_segment(source,node)
    old = "require(executed[key] == value, 'Protected collector-only contract changed: ' + key)"
    new = "require(_source_closed_packet(prep, executed) if key == 'packet' else executed[key] == value, 'Protected collector-only contract changed: ' + key)"
    require(before.count(old) == 1,'Unique strict packet source-comparison seam changed')
    after = before.replace(old,new)
    require(after.replace(new,old) == before,'Whole strict admission inverse differs outside source-overlay comparison')
    return before,after,old,new


def prepared():
    _,after,_,_ = admitted_source()
    runtime = original.prepared()
    scope = {**admission_basis.admitted.__globals__,'WORKER':Path(original.worker.__file__),'_source_closed_packet':source_closed_packet}
    exec(compile(after,str(Path(admission_basis.__file__))+':source-closed-packet','exec'),scope)
    runtime.assess.__globals__['admitted'] = scope['admitted']
    runtime.main.__globals__['__file__'] = str(Path(__file__).resolve())
    return runtime


if __name__ == '__main__':
    import os
    import sys
    if '--run' not in sys.argv[1:]:print('{"dispatch_allowed":false,"GPU_HTTP_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and all(os.environ.get(k) == '1' for k in
            ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'CPU/math1/emptyCUDA required')
        prepared().main()
