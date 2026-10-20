"""Checkpoint only the new816-lane preparation and prior terminal Git proof."""
import json
import os
from pathlib import Path
import resource
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PREP=HERE/'native_MTP2_extra5090_144_128_fd_v668'


if __name__=='__main__':
    os.chdir(ROOT)
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20))
    subprocess.run(['ionice','-c','3','-p',str(os.getpid())],check=True,capture_output=True)
    work=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/evidence_git_v713');work.mkdir()
    files={str(path.relative_to(ROOT)) for directory in (PREP,HERE/'extra5090_preparation_failure_v669',HERE/'extra5090_retention_preparation_failure_v677',HERE/'global_attention_M32_S1_v678',HERE/'quality_MTP2_nonregression_v680',HERE/'native_RPC_client_v684',HERE/'attention_backend_update_v682',HERE/'quality_preparation_missing_inputs_v696',HERE/'frozen_quality_inputs_v697',HERE/'quality_native_AA_v693',HERE/'quality_MTP2_native_control_v692',
                HERE.parent/'runs_global_M32_S1_compile_CPU_v687',HERE.parent/'runs_native_RPC_client_CPU_v684',HERE.parent/'runs_quality_benchmark_bridge_CPU_v680',
                HERE.parent/'runs_extra5090_payload_CPU_v701',HERE.parent/'runs_quality_APC_observer_CPU_v703',
                HERE.parent/'runs_native_RPC_scale768_CPU_v704',HERE.parent/'runs_frozen_retrieval_recovery_CPU_v697',HERE/'quality_native_AA_v710',
                HERE.parent/'runs_quality_native_AA_v693_failure',HERE.parent/'runs_extra5090_Git_CPU_v708')
           for path in directory.rglob('*') if path.is_file() and not path.is_symlink()}
    files.update(str((HERE/name).relative_to(ROOT)) for name in (
        'prepare_native_MTP2_extra5090_v668.py','prepare_native_MTP2_extra5090_generated_v668.py',
        'prepare_extra5090_closure_v670.py','retain_and_audit_v670_extra5090.py',
        'retain_and_audit_v670_extra5090_gpu.py','retain_and_audit_v671_extra5090_failure.py',
        'admit_extra5090_v672.py','prepare_extra5090_retention_v674.py','retain_extra5090_payload_v674.py',
        'retain_extra5090_failure_payload_v675.py','prepare_extra5090_git_retention_v676.py','commit_extra5090_v676.py',
        'prepare_global_M32_S1_v678.py','prepare_global_M32_S1_generated_v678.py',
        'prepare_capacity_and_stage_fixes_v686.py','retain_and_audit_v686_extra5090.py',
        'prepare_extra5090_corrected_retention_v689.py','retain_extra5090_payload_v689.py',
        'retain_extra5090_failure_payload_v690.py','commit_extra5090_v691.py',
        'prepare_MTP2_quality_generations_v692.py','audit_quality_v705.py',
        'retain_and_audit_v701_extra5090_payload.py','admit_quality_pair_v707.py',
        'retain_and_audit_v708_extra5090_git.py','commit_extra5090_v708.py',
        'prepare_native_AA_recovered_v710.py','admit_native_AA_recovered_v710.py',Path(__file__).name))
    files.update(str((ROOT/'benchmarks/training_perf'/name).relative_to(ROOT)) for name in (
        'inference_adk_qat_extra5090_load_audit.py','test_inference_adk_qat_extra5090_load_audit.py',
        'inference_adk_qat_global_s1_compile.py','test_inference_adk_qat_global_s1_compile.py',
        'inference_adk_qat_quality_v2.py','inference_adk_qat_mtp2_quality_v2.py','test_inference_adk_qat_quality_v2.py',
        'inference_adk_qat_rpc_client.c','inference_adk_qat_rpc_client_probe.py',
        'inference_adk_qat_global_s1_compile_v2.py','test_inference_adk_qat_global_s1_compile_v2.py',
        'inference_adk_qat_restore_quality_inputs.py','inference_adk_qat_rpc_client_scale.py',
        'inference_adk_qat_quality_apc.py','test_inference_adk_qat_quality_apc.py','inference_adk_qat_quality_v2_audit.py',
        'inference_adk_qat_quality_AA_recovered_audit.py'))
    files.add(str((HERE/'native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649/complete_evidence_git_verification_v665.json').relative_to(ROOT)))
    files=sorted(files)
    assert all((ROOT/path).is_file() and not (ROOT/path).is_symlink() for path in files)
    assert not any(path.endswith('.safetensors') or '\n' in path for path in files)
    pathspec=work/'file_paths.nul';pathspec.write_bytes(b''.join(path.encode()+b'\0' for path in files))
    git=['git','-c','gc.auto=0','-c','pack.threads=1','-c','index.threads=1','-c','core.preloadIndex=false',
         '-c','core.packedGitWindowSize=16m','-c','core.packedGitLimit=64m']
    for _ in range(15):
        if not (ROOT/'.git/index.lock').exists():break
        time.sleep(1)
    assert not (ROOT/'.git/index.lock').exists(),'Preserve the active shared index lock'
    expected=subprocess.run(git+['hash-object','--no-filters','--stdin-paths'],input='\n'.join(files)+'\n',
        text=True,capture_output=True,check=True,timeout=60).stdout.splitlines()
    with (work/'commit.log').open('x') as stream:
        for command in [['add','--force','--pathspec-from-file='+str(pathspec),'--pathspec-file-nul'],
                        ['commit','--quiet','--only','-m','Preserve zero-model native control setup failure and restore its validated compiler seed',
                         '--pathspec-from-file='+str(pathspec),'--pathspec-file-nul']]:
            subprocess.run(git+command,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=300)
    commit=subprocess.check_output(git+['log','-1','--format=%H','--',str(Path(__file__).relative_to(ROOT))],text=True).strip()
    tree=subprocess.check_output(git+['ls-tree','-r','-z','--full-tree',commit,'--',*files],timeout=60)
    actual={row.split(b'\t',1)[1].decode():row.split(b'\t',1)[0].split()[2].decode() for row in tree.split(b'\0')[:-1]}
    assert set(actual)==set(files)
    mismatches=[path for path,digest in zip(files,expected,strict=True) if actual[path]!=digest]
    result=dict(passed=not mismatches,commit=commit,verified_files=len(files),mismatches=mismatches,
        scope='Exact raw-file blob IDs for the native-control zero-model failure, exact serving-equivalent cache recovery and final full-inference Git proof, plus one-stage '
              'attention compile preparation, regression sources and original failure receipts. '
              'Shared staging preserved. No GPU, performance or quality qualification.')
    with (PREP/'source_checkpoint_v713.json').open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result));assert result['passed']
