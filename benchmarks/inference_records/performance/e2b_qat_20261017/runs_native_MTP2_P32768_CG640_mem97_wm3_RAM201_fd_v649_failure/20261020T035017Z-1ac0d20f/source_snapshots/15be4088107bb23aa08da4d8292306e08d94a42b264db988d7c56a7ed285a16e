"""Correct the rejected CPU301 config source location without changing its bytes."""
import ast
import hashlib
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    job = json.loads((HERE/'CPU_job.json').read_text())
    rejected = HERE/'rejected_CPU_v301'
    rows = json.loads((rejected/'source_manifest.json').read_text())['files']
    assert all(sha(Path(row['copy']))==row['sha256'] for row in rows)
    driver = next(Path(p) for p in job['source_sha256'] if p.endswith('/inference_adk_qat_mtp_prefill_cpu.py'))
    namespace = runpy.run_path(str(driver))
    local_config = namespace['MODEL_CONFIG']
    assert local_config==HERE/'model_config.json'
    assert sha(local_config)=='d1b2018bd9bd9459ce40b2998c0e32ab7df693053520cfbcdcf47a93cd4410d7'
    original = Path('/alex/gemma_swe_artifacts/models/gemma-4-e2b-it-qat-w4a16-ct/config.json')
    assert local_config.read_bytes()==original.read_bytes()
    del job['source_sha256'][str(original)]
    job['source_sha256'][str(driver)] = sha(driver)
    ast.parse(driver.read_text())
    added = [Path(__file__),local_config,HERE/'CPU_job.json',rejected/'source_manifest.json',
        rejected/'enqueue_rejection.json',*[Path(row['copy']) for row in rows]]
    job['source_sha256'].update({str(p):sha(p) for p in added})
    assert all(sha(Path(p))==digest for p,digest in job['source_sha256'].items())
    job['label']='adk-e2b-qat-MTP4-M32-joint-installers-CPU-20261018-v302'
    job['decision'] += (' Original CPU301 was rejected before admission because its model-config pin was outside the repository. All15 original source snapshots and rejection are retained. The corrected driver mounts a byte-identical local config copy and uses a fresh302 runtime namespace. Native source guards and fixture semantics are unchanged; no original file or weight is modified.')
    with (HERE/'CPU_job_v302.json').open('x') as stream:
        stream.write(json.dumps(job,indent=2)+'\n')
    print(json.dumps(dict(label=job['label'],source_pins=len(job['source_sha256']),
        config_byte_identity=True,prepared=True)))
