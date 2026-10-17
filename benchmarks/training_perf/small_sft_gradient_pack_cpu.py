"""Reuse unchanged eight CPU cases; audit corrected SASS branch recognition."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    artifacts = Path('/alex/gemma_swe_artifacts/small_sft70_20261016')
    old = json.loads((artifacts/'small-sft70-gradient-pack64-CPU-20261017-v1.json').read_text())
    suite = ET.parse(artifacts/'gradient-pack64-CPU-v1/pytest.xml').getroot().find('testsuite')
    assert int(suite.attrib['tests']) == 8 and int(suite.attrib['failures']) == int(suite.attrib['errors']) == 0
    for name in ('small_sft_gradient_layout.py','test_small_sft_gradient_layout.py','small_sft_sparse_score.py','small_sft_score_attention.py'):
        path = root/'benchmarks/training_perf'/name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == old['source_sha256'][str(path)]
    result = subprocess.run([str(root/'benchmarks/.venv/bin/python'),str(artifacts/'gradient_pack64_offline_v2.py')],
                            capture_output=True,text=True,timeout=150,cwd=root)
    (output/'compile.stdout').write_text(result.stdout)
    (output/'compile.stderr').write_text(result.stderr)
    if result.returncode:
        raise RuntimeError('Corrected full-dP compile proof failed: '+result.stderr[-2000:])
    gate = json.loads((artifacts/'gradient-pack64-offline-v2/gate.json').read_text())
    assert gate['passed'] and len(gate['shapes']) == 32 and gate['CPU_branch_parser_regressions'] == 5
    (output/'result.json').write_text(json.dumps(dict(passed=True,reused_unchanged_CPU_tests=8,
        CPU_branch_parser_regressions=5,compiled_shapes=32),indent=2)+'\n')
    print(result.stdout,flush=True)


if __name__ == '__main__':
    main()
