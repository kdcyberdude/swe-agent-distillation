"""CPU-only fresh103 environment packet; emit root commands, never execute them."""
import argparse, ast, hashlib, json, os, sys
from datetime import datetime, timezone
from pathlib import Path
H = Path(__file__).resolve().parent
B = H.parents[2]/"benchmarks/results/training_perf"
KEEPER = "gemma-swe-unsloth-cpu-baseline103-v2"
VOLUME = "gemma-swe-unsloth-env103-12g-v2"
OWNER = "baseline32k-unsloth103-fresh-runtime2-v1"
LOCK = H/"baseline32k-unsloth-large-baseline-full-lock-v2.requirements.lock.txt"
LOCK_SHA = "3e2ffd12b1d9e26d774f7fb8cee78ff3f5ed748ba52b1099e4fc8928fbef5890"
BOOT = "a5adb866-dc27-4b75-85d1-e51646ddc9ec"
PROPOSAL_NAME = "baseline32k-unsloth103-fresh-runtime2-proposal-v1.json"
RUNTIME_NAME = "baseline32k-unsloth103-fresh-runtime2-actual-v1.json"
INSTALL_NAME = "baseline32k-unsloth103-fresh-runtime2-install-actual-v1.json"


def pin(path):
    raw=Path(path).read_bytes()
    assert len(raw)<=2**20
    return dict(path=str(Path(path).resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def inverse(text,pairs):
    changed=text
    counts=[]
    for before,after in pairs:
        count=changed.count(before);assert count>=1,before
        counts.append(count);changed=changed.replace(before,after)
    restored=changed
    for before,after in reversed(pairs):restored=restored.replace(after,before)
    assert restored==text
    ast.parse(changed)
    return dict(passed=True,original_sha256=hashlib.sha256(text.encode()).hexdigest(),changed_sha256=hashlib.sha256(changed.encode()).hexdigest(),pairs=pairs,occurrence_counts=counts,whole_inverse=True,source=changed)


def packet():
    assert os.sched_getaffinity(0)=={43}
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==BOOT
    old=json.loads((H/'baseline32k-unsloth-large-persistent-container-proposal-v1.json').read_text())
    ingress=json.loads((H/'baseline32k-unsloth-large-wheel-ingress-PREP-v2.json').read_text())
    installed=json.loads((H/'baseline32k-unsloth-large-package-install-v2.json').read_text())
    gate=json.loads((H/'baseline32k-unsloth103-runtime-gates-v1.json').read_text())
    assert pin(LOCK)['sha256']==LOCK_SHA and installed['passed'] and installed['lock_SHA256']==LOCK_SHA
    oldcommands=old['concrete_preparation_commands_not_executed']
    rename={old['keeper']:KEEPER,old['volume']:VOLUME,str(H/'baseline32k-unsloth-large-baseline-full-lock-v1.requirements.lock.txt'):str(LOCK),'41':'40'}
    def renamed_token(token, mapping):
        if token in mapping:return mapping[token]
        for before,after in mapping.items():
            if before not in ('40','41'):token=token.replace(before,after)
        return token
    commands={k:[renamed_token(x,rename) for x in oldcommands[k]] for k in ('create_single_named_tmpfs_volume','start_CPU_only_persistent_keeper','initialize_dirs','create_isolated_venv','metadata_only_check')}
    for k in ('create_single_named_tmpfs_volume','start_CPU_only_persistent_keeper'):
        restored=[renamed_token(x,{v:k for k,v in rename.items()}) for x in commands[k]]
        assert restored==oldcommands[k]
        commands[k][3:3]=['--label','gemma-swe.unsloth-owner='+OWNER]
    # This mounts corrected direct-URL lock at ingress: no write into/reuse of old env.
    sync=list(ingress['proposed_in_container_sync'])
    assert '--torch-backend' not in sync and '--require-hashes' in sync and '--no-cache' in sync
    assert sync[-1]=='/env/receipts/requirements-large103-v2.txt'
    sync[-1]='/input/requirements.lock.txt'
    commands['exact_hash_pinned_sync']=['docker','exec',KEEPER,*sync]
    start=commands['start_CPU_only_persistent_keeper']
    assert start[start.index('--cpuset-cpus')+1]=='40' and start[-1]=='import time; time.sleep(21600)'
    assert 'type=volume,src='+VOLUME+',dst=/env' in start
    assert 'type=bind,src='+str(LOCK)+',dst=/input/requirements.lock.txt,readonly' in start
    assert all(old['volume'] not in x and 'full-lock-v1.requirements.lock.txt' not in x for x in start)
    assert '--gpus' not in start and '--pull' in start and start[start.index('--pull')+1]=='never'
    # Import only retained stdlib controller modules to inspect effective source, never call run.
    sys.path.insert(0,str(H))
    prior=__import__('baseline32k-unsloth-large-package-install-v2')
    installer=inverse(prior._run_changed,[
        ("HERE/(PREFIX+'persistent-container-proposal-v1.json')", "HERE/"+repr(PROPOSAL_NAME)),
        ("029336a0b7ad9a766e42cfe71d6dc267f8b1a3e86331c84d3c1cb113b8078382", "ROOT_NEW_PROPOSAL_SHA256"),
        ("HERE/(PREFIX+'persistent-runtime-v1.json')", "HERE/"+repr(RUNTIME_NAME)),
        ("lock=dependency['full_hash_lock']", "lock=proposal['evidence']['exact_lock']"),
        ("baseline32k-unsloth-large-persistent-runtime-v1",OWNER),
        ("config['CpusetCpus'] == '41'","config['CpusetCpus'] == '40'"),
        ("CPU=41,controller_CPU=46","CPU=40,controller_CPU=46"),
        ("CPU41 installer","CPU40 installer"),
        ("os.sched_getaffinity(0)=={41}","os.sched_getaffinity(0)=={40}"),
        ("-large103-v2.log","-runtime2-v1.log"),
        ("install-large103-process-group-v2.pid","install-runtime2-process-group-v1.pid")])
    keeper_source=(H/'baseline32k-unsloth-persistent-runtime-v1.py').read_text()
    keeper_run=next(x for x in ast.parse(keeper_source).body if isinstance(x,ast.FunctionDef) and x.name=='run')
    keeper=inverse(ast.get_source_segment(keeper_source,keeper_run),[
        ('5074b9305600b9967668b6e73c464c5035a639e9c5e66afec458e1f8fdca8230','ROOT_NEW_PROPOSAL_SHA256'),
        ('baseline32k-unsloth-isolated-lock-v1.requirements.lock.txt',LOCK.name),
        ('35feca9af25a874fa885f932064764df231f325bce65046ccae19c31d34d56c0',LOCK_SHA),
        ('keeper_lifetime_seconds=10800','keeper_lifetime_seconds=21600'),
        ('keeper_CPU=44','keeper_CPU=40'),
        ("config['CpusetCpus'] == '44'","config['CpusetCpus'] == '40'"),
        ('assert not RECEIPT.exists() and not INTENT.exists()',"assert not RECEIPT.exists() and not INTENT.exists()\n    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==EXPECTED_BOOT"),
        ("assert not queue['running'] and not queue['pending'] and not queue['sensing_error']","assert not queue['running'] and not queue['pending'] and not queue['orphaned_jobs'] and not queue['sensing_error']")])
    filenames=['baseline32k-unsloth-large-persistent-container-proposal-v1.json','baseline32k-unsloth-large-persistent-runtime-v1.json','baseline32k-unsloth-large-package-install-v2.py','baseline32k-unsloth-large-package-install-v2.json','baseline32k-unsloth-large-wheel-ingress-PREP-v2.json','baseline32k-unsloth-large-baseline-full-lock-v2.requirements.lock.txt','baseline32k-unsloth-large-baseline-dependency-proof-v1.json','baseline32k-unsloth-shared-quota-proof-v1.json','baseline32k-unsloth-large-TRL028-import-compat-v1.py','baseline32k-unsloth-large-TRL028-import-compat-actual-v1.json','baseline32k-unsloth103-runtime-gates-v1.json','baseline32k-unsloth-persistent-runtime-v1.py']
    sources=[pin(H/f) for f in filenames]+[pin(B/'unsloth-large-package-source-v1/manifest.json'),pin(B/'unsloth-large-package-source-post-compat-v1/manifest.json')]
    actual=installed['actual']
    identities=dict(proposal=PROPOSAL_NAME,keeper_controller='baseline32k-unsloth103-fresh-runtime2-controller-v1.py',keeper_intent='baseline32k-unsloth103-fresh-runtime2-intent-v1.json',keeper_actual=RUNTIME_NAME,installer_controller='baseline32k-unsloth103-fresh-runtime2-install-controller-v1.py',installer_intent='baseline32k-unsloth103-fresh-runtime2-install-intent-v1.json',installer_actual=INSTALL_NAME,compat_controller='baseline32k-unsloth103-fresh-runtime2-TRL028-compat-v1.py',compat_actual='baseline32k-unsloth103-fresh-runtime2-TRL028-compat-actual-v1.json',source_export='unsloth103-runtime2-package-source-v1/manifest.json',postcompat_export='unsloth103-runtime2-postcompat-source-v1/manifest.json',runtime_gate='baseline32k-unsloth103-runtime-gates-v2.json')
    return dict(schema='baseline32k_unsloth103_fresh_runtime2_PREP_v1',created_UTC=datetime.now(timezone.utc).isoformat(),status='CPU_SOURCE_READY_ROOT_SETUP_AND_ACTUAL_GATES_HELD',default_off=True,root_only=True,execution_allowed_now=False,expected_boot_id=BOOT,keeper=KEEPER,volume=VOLUME,owner=OWNER,sources=sources,concrete_preparation_commands_not_executed=commands,expected_packages=installed['expected_packages'],evidence=dict(exact_lock=pin(LOCK),full_dependency_proof=pin(H/'baseline32k-unsloth-large-baseline-dependency-proof-v1.json'),shared_quota_proof=pin(H/'baseline32k-unsloth-shared-quota-proof-v1.json')),bounds=dict(keeper_CPU=40,controller_CPU=46,keeper_lifetime_seconds=21600,keeper_RAM_bytes=16*2**30,keeper_swap_bytes=0,shared_tmpfs_bytes=12*2**30,setup_seconds=60,setup_cleanup_seconds=10,installer_seconds=900,installer_parent_seconds=920,installer_cleanup_seconds=10,log_per_phase_bytes=4*2**20,host_stdout_stderr_bytes=4*2**20,compressed_wheel_header_estimate_bytes=2974421520,network_wire_cap_bytes=None,model_dataset_download_bytes=0,GPU_devices=0,image_pull=False),transport=dict(wheel_cache_verified=False,wheel_cache_availability=None,network_required_if_cache_missing=True,exact_hash_verified103_only=True,original_success_seconds=actual['seconds'],original_used_tmpfs_bytes=actual['shared_used_bytes'],original_memory_peak_bytes=int(actual['memory_peak']),original_actual_network_bytes=None,network_budget_scope='2,974,421,520B compressed selected-artifact header estimate; not enforced wire cap. Root must approve/record actual transport budget before bounded900s sync. No models/datasets mounted or downloaded.'),controller_source_CPUproof=dict(passed=True,keeper=keeper,installer=installer,commands_inverse=True,root_final_proposal_hash_placeholder=True,run_functions_executed=0),fresh_root_identities=identities,root_controller_globals=dict(PROPOSAL=str(H/PROPOSAL_NAME),RECEIPT=str(H/RUNTIME_NAME),INTENT=str(H/identities['keeper_intent']),VOLUME=VOLUME,KEEPER=KEEPER,LABEL='gemma-swe.unsloth-owner='+OWNER,EXPECTED_BOOT=BOOT,installer_RECEIPT=str(H/INSTALL_NAME),installer_INTENT=str(H/identities['installer_intent']),NEW_LOCK_SHA=LOCK_SHA,INGRESS_SHA='root_new_proposal_sha',stage_ingress='return new proposal commands after exact source, lock and dependency checks; corrected lock already RO-mounted, no old Docker staging call'),remaining_root_gates=['Fresh keeper/volume names absent, same actual image/UV identity, current boot/owner/leases/queue/orphans/RAM/CPU40 and no controlled comparison contention; no changes to old keeper expiry15:07:37UTC.', 'Freeze own fresh proposal/controllers; replace ROOT_NEW_PROPOSAL_SHA256 with actual fresh proposal hash; all new intent/receipts exclusive-write, no old receipt relabel.', 'Exact all103 metadata == unchanged assignment and uv pipcheck; actual new keeper ID/CPU40/cgroups/quota/no GPU/mounts/created/expires recorded.', 'Export actual installed text whitelist into NEW runtime2 directory; keep expected byte hashes separate from actual fresh provenance. No framework/model loads for exports.', 'Reuse only earned bool TRL source edit: original f9ac52902fdb128dcdfddbf2167b1d3bc61e38dba1e023e0b9ad78efc4f7d62c and target e5dfebbb7869372db172befd5847d756ca373ec0546ac4aa6fbee43713b63fd3; fresh CPU40 source inverse/actual source/keeper/install/source-export receipts required.', 'NEW runtime gate schema baseline32k_unsloth103_runtime_gate_v1 binds actual new keeperID, boot, new install/compat/export hashes and full lock. passed_CPU_install_dependencies remains false/unknown until new actual install and pipcheck.', 'Append worker/CPUproof/PREP/AP/parent versions to bind NEW runtime-gate SHA/keeperID/source ingress. Frozen worker10/parent13 and prior small workers bind104fa7 old gate and cannot simply reuse it.', 'GPU imports, SM89/SM120, actual packedW4, placement, peer transfers, update, context fit, quality, MFU and GB202/all6 underload counters remain separately held. GPU2 passive readiness is not all6 underload qualification.'],preservation=dict(old_keeper='gemma-swe-unsloth-cpu-baseline103-v1',old_volume='gemma-swe-unsloth-env103-12g-v1',extend_restart_reuse_remove_old=False,preserve_inputs_sources_controls_failures_receipts=True,old_runtime_gate_sha256='104fa7d817aad9d704350e45b05980e2c521fa7b72e074c15ad8340c308d7a59',cleanup='Only NEW owner-labelled keeper/volume may be cleaned on failed setup, after exact identity checks. Preserve other objects and old volatile results already retained by root.'),qualification=dict(new_runtime_created=None,new_packages_installed=None,new_compat_applied=None,framework_imports=None,GPU_or_training=None),audit=dict(CPU43=True,Docker_calls=0,GPU_calls=0,framework_imports=0,network_bytes=0,old_files_mutated=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--emit',action='store_true');args=parser.parse_args()
    if args.emit:
        report=packet();report['source']=pin(__file__)
        output=H/'baseline32k-unsloth103-fresh-runtime2-PREP-v1.json'
        with output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
        print(json.dumps(dict(status=report['status'],output=pin(output),Docker_calls=0,GPU_calls=0)))
    else:print('{"default_off":true,"Docker_calls":0,"GPU_calls":0,"package_downloads":0}')
