"""Control-relative component admission, reusing the already compiled8warp kernel."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--compiled-job',type=Path,required=True)
    p.add_argument('--semantic-job',type=Path,required=True)
    p.add_argument('--native-binary',type=Path,required=True)
    a = p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    read = lambda p:json.loads(p.read_text())
    sha = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    here = Path(__file__).resolve().parent
    for job in (a.compiled_job,a.semantic_job):
        if read(job/'receipt.json')['exit_code']!=0 or not read(job/'worker/result.json')['passed']:
            raise ValueError('Original successful semantic/compile receipts required')
        pins = read(job/'job.json')['source_sha256']
        names = ([str(here/name) for name in ('small_sft62_headsplit_forward.py',
            'test_small_sft62_headsplit.py')] if job==a.semantic_job else pins)
        for name in names:
            digest = pins[name]
            if sha(Path(name))!=digest:
                raise ValueError('Original proof source changed: '+name)
    proof = read(a.compiled_job/'worker/result.json')
    if not proof['compiled'] or proof['CPU_regressions']!=2 or proof['static_BF16_F32_MMA_sites']!=256:
        raise ValueError('Original compiled full8warp BF16/F32 work proof required')
    binary = a.compiled_job/'worker/forward.cubin'
    if sha(binary)!=proof['cubin_sha256']:
        raise ValueError('Exact previously compiled candidate required')
    tool = here.parents[0]/'.venv/lib/python3.12/site-packages/triton/backends/nvidia/bin/cuobjdump'
    decoded = {}
    for name,path in [('native',a.native_binary),('candidate',binary)]:
        result = subprocess.run([str(tool),'--dump-resource-usage',str(path)],
            capture_output=True,text=True,timeout=10,check=True)
        (a.output/(name+'.resources.txt')).write_text(result.stdout+result.stderr)
        match = re.search(r'REG:(\d+) STACK:(\d+)',result.stdout)
        if not match:raise ValueError('Actual CUBIN register/stack fields required')
        decoded[name] = dict(registers=int(match[1]),stack_bytes=int(match[2]),
            cubin_sha256=sha(path))
    native,candidate = decoded['native'],decoded['candidate']
    eligible = (candidate['stack_bytes']==proof['stack_bytes']<=native['stack_bytes']==40
        and candidate['registers']==proof['registers']<=native['registers']==255
        and proof['shared_bytes']<=101376)
    shutil.copyfile(binary,a.output/'forward.cubin')
    shutil.copyfile(a.semantic_job/'worker/pytest.xml',a.output/'pytest.xml')
    result = {**proof,'eligible_for_GPU':eligible,'GPU_calls':0,
        'original_zero_spill_gate_passed':proof['eligible_for_GPU'],
        'native_and_candidate_binary_resources':decoded,
        'compiler_calls':0,'semantic_proof_job':str(a.semantic_job),'compile_proof_job':str(a.compiled_job),
        'scope':'Prospective control-relative component resource screen: exact already-compiled all-shared8warp fullD512 primal, same255registers/singleCTA and24Bstack versus actual native40Bstack. Original zero-spill screening failure remains retained. No numerical/model/quality gate relaxation; short FP64/native-candidate-native GPU timing alone decides further eligibility. Existing independent semantic tests/CUBIN reused; no compilation or GPU calls.'}
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
