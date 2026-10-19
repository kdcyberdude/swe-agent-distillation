"""Mirror this continuation's immutable inputs and retained evidence; delete nothing."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
TARGET=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/post_profile_evidence_checkpoint_v200')

def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    selected=[BASE/'README.md',Path(__file__)]
    selected += [ROOT/'benchmarks/training_perf'/name for name in ('inference_adk_qat_executor_witness.py',
        'test_inference_adk_qat_executor_witness.py','inference_adk_qat_executor_repeat.py','test_inference_adk_qat_executor_repeat.py')]
    names=['resume_after_firmware_v180','prefill_native_model_v181','native_after_firmware_v182',
        'prefill_after_firmware_v183','after_firmware_audit_v184','owned_cpu_profile_v185',
        'owned_cpu_profile_v186','owned_cpu_profile_v187','executor_native_v188','executor_repeat_v189','native_uni_after_firmware_v190']
    selected += [BASE/'preparation'/name for name in names]
    selected += [BASE/'preparation'/name for name in ('audit_after_firmware_v184.py',
        'profile_owned_cpu_v185.py','profile_owned_cpu_v186.py','profile_owned_cpu_v187.py')]
    selected += [BASE/name for name in ('runs_prefill_native_sm120_v181','runs_prefill_native_sm89_v181',
        'runs_native_after_firmware_v182','runs_prefill_after_firmware_v183',
        'runs_executor_native_sm120_v188','runs_executor_native_sm89_v188','runs_executor_repeat_sm89_v189')]
    selected += [BASE/'preparation'/name for name in ('audit_native_uni_v192.py','audit_native_uni_profile_v196.py','retain_and_audit_v196.py','native_uni_profile_v193','task_input_probe_v194','native_actor_memory_v195','native_uni_launch_gaps_v197','native_tokenizer_preload_v198','native_client_mock_v199')]
    selected += [BASE/name for name in ('runs_native_uni_after_firmware_v190','runs_native_uni_profile_v193','runs_native_uni_profile_closure_CPU_v196','runs_native_uni_launch_gaps_CPU_v197')]
    files=sorted({p for source in selected for p in ([source] if source.is_file() else source.rglob('*'))
                  if p.is_file() and not p.is_symlink()})
    TARGET.mkdir(exist_ok=False);manifest=[]
    for source in files:
        relative=source.relative_to(ROOT);target=TARGET/relative;target.parent.mkdir(parents=True,exist_ok=True)
        before=sha(source);shutil.copyfile(source,target);assert sha(target)==before and sha(source)==before
        manifest.append(dict(source=str(source),stored_path=str(relative),bytes=source.stat().st_size,sha256=before))
    value=dict(files=manifest,count=len(manifest),bytes=sum(r['bytes'] for r in manifest),
        runtime_and_model_files_excluded=True,episodes='V182/V183 completed/partial inference snapshots are separately retained in Git-facing episodes; their original runtime sources remain on /alex. No evidence or runtime input was deleted.',
        scope='Snapshot after V190/V193 close and V196/V197 CPU readouts, including all listed successful/failed diagnostics. Raw GPU traces remain on /alex with verified SHA manifests; completed/partial episodes remain Git-facing. No candidate is promoted and no input/evidence is deleted.')
    (TARGET/'manifest.json').write_text(json.dumps(value,indent=2)+'\n')
    (BASE/'preparation/post_profile_evidence_checkpoint_v200.json').write_text(json.dumps(dict(target=str(TARGET),manifest_sha256=sha(TARGET/'manifest.json'),count=value['count'],bytes=value['bytes'],scope=value['scope']),indent=2)+'\n')
    print(json.dumps({k:value[k] for k in ('count','bytes','scope')}))
