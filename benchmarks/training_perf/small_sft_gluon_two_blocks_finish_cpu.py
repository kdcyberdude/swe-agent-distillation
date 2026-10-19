"""Re-audit unchanged compiled binaries after correcting PTX dimension parsing."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

from small_sft_ptx_launch import block_shape
from small_sft_receiver_heads_readout import O,Q,read,sha


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    output = parser.parse_args().output
    assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
    output.mkdir(parents=True,exist_ok=False)
    H = Path(__file__).resolve().parent
    command = ['/home/kd/.local/bin/uv','run','--no-project','--python',sys.executable,
        '--with','pytest','python','-m','pytest','-q','-p','no:cacheprovider',
        str(H/'test_small_sft_ptx_launch.py'),'--junitxml='+str(output/'pytest.xml')]
    child = subprocess.run(command,capture_output=True,text=True,timeout=45)
    (output/'pytest.stdout').write_text(child.stdout);(output/'pytest.stderr').write_text(child.stderr)
    assert child.returncode==0,child.stderr+child.stdout
    suite = ET.parse(output/'pytest.xml').getroot().find('testsuite')
    assert int(suite.attrib['tests'])==8 and all(int(suite.attrib[k])==0 for k in ('errors','failures','skipped'))
    label = 'small-sft70-gluon-two-blocks-CPU-20261018-v1'
    receipt,job = read(Q/label/'receipt.json'),read(Q/label/'job.json')
    assert receipt['exit_code']==1 and receipt['reason']=='completed' and not receipt['timed_out']
    for name,digest in job['source_sha256'].items():assert sha(Q/label/'sources'/digest)==digest,name
    changed = {name for name,digest in job['source_sha256'].items() if sha(Path(name))!=digest}
    assert changed=={str(H/'small_sft_gluon_two_blocks_cpu.py')}
    original = O/'gluon-two-blocks-CPU-v1'
    suite = ET.parse(original/'pytest.xml').getroot().find('testsuite')
    assert int(suite.attrib['tests'])==2 and all(int(suite.attrib[k])==0 for k in ('errors','failures','skipped'))
    gate = read(original/'offline/gate.json')
    assert gate['analysis_completed'] and gate['CUDA_initialized'] is False
    assert {row['arch'] for row in gate['rows']}=={89,120}
    import small_sft_gluon_two_blocks as implementation
    source_lines = implementation.source().splitlines()
    files = [Q/label/name for name in ('job.json','launch.json','receipt.json')]+[original/'offline/gate.json',original/'pytest.xml']
    files += [original/'offline'/f'sm{arch}'/name for arch in (89,120) for name in ('result.json','forward.ttgir','forward.ptx','forward.cubin','reassembled.cubin','ptxas.log')]
    input_digests = {str(path):sha(path) for path in files}
    (output/'inputs.json').write_text(json.dumps(dict(files=input_digests),indent=2)+'\n')
    rows = []
    for old in gate['rows']:
        row = dict(old);arch = row['arch'];folder = original/'offline'/f'sm{arch}'
        assert row['compiled'] and row['reassembled_matches']
        assert (folder/'forward.cubin').read_bytes()==(folder/'reassembled.cubin').read_bytes()
        log = (folder/'ptxas.log').read_text()
        for key,pattern in [('registers',r'Used (\d+) registers'),('stack_bytes',r'(\d+) bytes stack frame'),
                            ('spill_store_bytes',r'(\d+) bytes spill stores'),('spill_load_bytes',r'(\d+) bytes spill loads')]:
            assert int(re.search(pattern,log).group(1))==row[key]
        control = read(O/'query-resident-forward-offline-v1'/f'sm{arch}-control/result.json')
        assert row['shared_bytes']<=101376 and row['registers']<=255
        assert all(row[key]<=control[key] for key in ('stack_bytes','spill_store_bytes','spill_load_bytes'))
        ptx = (folder/'forward.ptx').read_text()
        assert block_shape(ptx)==('reqntid',(128,1,1)) and 'cvt.rn.f16' not in ptx
        ir = (folder/'forward.ttgir').read_text()
        assert ir.count('tt.dot')==8 and ir.count('scf.for')==1
        assert 'warpsPerCTA = [2, 2]' in ir and 'warpsPerCTA = [1, 4]' in ir
        counts = dict(QK=0,PV=0,unclassified=0);location = None
        for line in ptx.splitlines():
            match = re.search(r'\.loc\s+(\d+)\s+(\d+)',line)
            if match:location = tuple(map(int,match.groups()))
            if 'mma.sync.' not in line:continue
            assert '.f32.bf16.bf16.f32' in line
            origin = source_lines[location[1]-1] if location and location[0]==1 and 0<location[1]<=len(source_lines) else ''
            product = 'QK' if 'score = mma_v2(' in origin else 'PV' if re.search(r'n[0-3] = mma_v2\(',origin) else 'unclassified'
            counts[product] += 1
        assert counts==dict(QK=64,PV=64,unclassified=0)
        registers = 2*((row['registers']+7)//8*8)*128*4
        shared = 2*row['shared_bytes']
        assert registers<=65536*4 and shared<=101376
        row.update(MMA_by_product_per_32_keys=counts,original_MMA_work_preserved=True,
            normalized_warp_MMA_per64query64keys=sum(counts.values())*4*2*2,
            threads_per_CTA=128,two_blocks_register_bytes_bound=registers,two_blocks_shared_bytes=shared,
            two_blocks_fit_register_shared_budgets=True,eligible_for_GPU=True,
            compiler_artifacts_reused=True,CUBIN_sha256=sha(folder/'forward.cubin'))
        assert row['normalized_warp_MMA_per64query64keys']==2048
        target = output/'offline'/f'sm{arch}';target.mkdir(parents=True)
        for name in ('forward.ttgir','forward.ptx','forward.cubin','reassembled.cubin','ptxas.log'):
            (target/name).symlink_to((folder/name).resolve())
        (target/'result.json').write_text(json.dumps(row,indent=2)+'\n');rows.append(row)
    assert all(sha(Path(name))==digest for name,digest in input_digests.items())
    import torch
    assert not torch.cuda.is_initialized()
    result = dict(passed=True,analysis_completed=True,rows=rows,CUDA_initialized=False,
        parser_tests=8,retained_launch_tests=2,compiler_artifacts_reused=True,
        source_archives_verified=len(job['source_sha256']),inputs_sha256=sha(output/'inputs.json'),
        scope='Only the invalid explicit-three-dimension parser assumption changed. Unchanged original CUBIN/PTX/reassembly/resource/native caps/source/fullQKPV/128threads/2048normalizedwork re-audited. Two-block capacity is conditional, not occupancy or speed. No CUDA, recompilation, FP32, model, quality or MFU qualification.')
    (output/'offline/gate.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
