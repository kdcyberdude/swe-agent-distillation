"""Default-off bounded private startup using the original lease and owner bodies."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import time
from types import ModuleType

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
HERE = ROOT / 'benchmarks/training_perf/research'
PREFIX = 'grpo31-native-M2-cache-metadata-recovery-resume-20261011-'
PREPARATION = HERE / (PREFIX + 'parent-preparation-v1.json')
AUTHORITY = HERE / 'grpo31-current-boot-startup-authority-resume-20261011-helper-v2.py'
AUTHORITY_SHA = '5adaf9cb2ea648cbd522aa3adda847f95f354acd5527775d4fc97c9139eb6573'
LEASE = ROOT / 'grpo_workstation_lab/orchestration/lease_run.py'
LEASE_SHA = '0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307'
OWNERSHIP = ROOT / 'grpo_workstation_lab/orchestration/qatservicev90_eval_parent_support_v1.py'
OWNERSHIP_SHA = '27d9ab0d14b77b0dd7fc879fc676b6a8e0c00822cb34136f9813dbb36a6babc7'
CLEANUP = ROOT / 'grpo_workstation_lab/orchestration/launch_context32k13_parent_v1.py'
CLEANUP_SHA = '8bcf390bc9273b464869e5eda3c2e873cded461d93e23871c98173cfcf684529'
GPU_UUID = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
BOOT = '16a0d926-5510-458c-b152-0d03b3cbc079'


def require(ok, message):
    if not ok: raise ValueError(message)


def frozen(path, digest):
    raw = path.read_bytes()
    require(len(raw) <= 2**21 and hashlib.sha256(raw).hexdigest() == digest, 'Frozen parent provider changed')
    return raw


def authority():
    m = ModuleType('_startup_authority'); m.__file__ = str(AUTHORITY)
    exec(compile(frozen(AUTHORITY, AUTHORITY_SHA), str(AUTHORITY), 'exec'), m.__dict__)
    return m


def lease_tree():
    """Original launch predicates; three launch seams plus durable reservation."""
    original = frozen(LEASE, LEASE_SHA).decode()
    before = '    req = manifest["resource_request"]\n    argv = systemd_command(manifest)'
    after = '    req = dict(manifest["resource_request"], timeout_seconds=180)\n    argv = systemd_command(manifest)'
    require(original.count(before) == 1, 'One original lease request')
    result = original.replace(before, after)
    launch_before = '        result = subprocess.run(argv, text=True, capture_output=True, check=False)'
    tree = ast.parse(original)
    launch = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'launch')
    locked = next(n for n in launch.body if isinstance(n, ast.With))
    lease_row = next(n for n in locked.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'lease' for t in n.targets))
    reservation = '\n'.join('        ' + line for line in ast.unparse(lease_row).splitlines())
    launch_after = ('        active, pid = "startup_reserved_or_unresolved", "0"\n' + reservation + '\n'
        '        lease["startup_reserved_or_unresolved"] = True\n'
        '        state["leases"].append(lease)\n        state["active_lab_jobs"].append(lease)\n'
        '        atomic_json(STATE, state)\n'
        '        result = subprocess.run(argv, text=True, capture_output=True, check=False, timeout=15)')
    require(result.count(launch_before) == 1, 'One native launch')
    result = result.replace(launch_before, launch_after)
    append_before = '        state["leases"].append(lease)\n        state["active_lab_jobs"].append(lease)\n        state["stage"] = "bounded_gpu_probe"'
    append_after = ('        lease["startup_reserved_or_unresolved"] = True\n'
        '        state["leases"] = [row for row in state["leases"] if row.get("id") != manifest["id"]] + [lease]\n'
        '        state["active_lab_jobs"] = [row for row in state["active_lab_jobs"] if row.get("id") != manifest["id"]] + [lease]\n'
        '        state["stage"] = "bounded_gpu_probe"')
    require(result.count(append_before) == 1, 'One successful lease update')
    result = result.replace(append_before, append_after)
    inverse = result.replace(append_after, append_before).replace(launch_after, launch_before).replace(after, before)
    require(inverse == original, 'Whole original lease inverse')
    return ast.parse(result)


def ownership():
    tree = ast.parse(frozen(OWNERSHIP, OWNERSHIP_SHA))
    names = {'Ops', 'identity', 'stop_owned', 'terminal_owned', 'create', 'command_line', '_returned_invocation'}
    body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) and not (isinstance(n, ast.ImportFrom) and n.module == 'lease_run')
        or isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
        or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ('INVOCATION', 'RETURNED_UNIT') for t in n.targets)]
    m = ModuleType('_startup_original_ownership'); m.__file__ = str(OWNERSHIP); m.ROOT = ROOT
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(OWNERSHIP), 'exec'), m.__dict__)
    return m


def cleanup_function(lease, own, ops):
    source = frozen(CLEANUP, CLEANUP_SHA).decode(); tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'cleanup')
    before = "if match(row): row['state_at_launch'] = 'ended'"
    after = "if match(row): row['state_at_launch'] = 'ended'; row['startup_reserved_or_unresolved'] = False"
    raw = ast.get_source_segment(source, fn); require(raw.count(before) == 1, 'One original terminal reconciliation')
    patched = raw.replace(before, after); require(patched.replace(after, before) == raw, 'Exact cleanup inverse')
    p = ModuleType('_startup_owner_ops')
    p.stop_owned, p.terminal_owned, p.create = own.stop_owned, own.terminal_owned, own.create
    p.Ops = lambda: ops
    ns = dict(p=p, lease=lease, fcntl=lease.fcntl, load=lambda path: json.loads(path.read_text()))
    exec(compile(patched, str(CLEANUP), 'exec'), ns)
    return ns['cleanup']


def permit_gate(plan, prep, prep_ref):
    require(plan['schema'] == 'grpo31_private_startup_parent_root_admission_v1'
        and plan['root_authorized_once'] is True and plan['source_review_passed'] is True
        and plan['parent_preparation'] == prep_ref, 'Explicit exact root parent authority')
    require(plan['resource_limits'] == prep['future_root_resource_limits'], 'Exact parent/child resource limits')
    cpus = plan['child_CPU_affinity']
    require(len(cpus) == len(set(cpus)) == 2 and all(type(c) is int and c >= 0 for c in cpus)
        and plan['parent_CPU_affinity'] not in cpus and type(plan['parent_CPU_affinity']) is int,
        'One disjoint parent CPU plus eight child CPUs')
    require(plan['exclusive_GPU0_queue_reservation_held_until_terminal'] is True, 'Root GPU0 reservation through cleanup')
    for name in ('independent_parent_review', 'startup_admission', 'sealed_manifest', 'root_current_boot_authority_review', 'native_library_hash', 'lease_and_availability_authority'):
        ref = plan[name]; require(type(ref) is dict and Path(ref['path']).is_absolute()
            and type(ref['bytes']) is int and 0 < ref['bytes'] <= 2**21
            and type(ref['sha256']) is str and len(ref['sha256']) == 64, 'Complete root provider: ' + name)
    require(plan['root_current_boot_authority_review'] == prep['root_current_boot_authority_review']
        and plan['native_library_hash'] == prep['native_library_hash'], 'Exact earned root model/library authority')


def witness_gate(row, owner, manifest, native, ops, compute_apps, manifest_sha, provenance):
    pid = row['pid']
    require(row['schema'] == 'grpo31_resident_decode_actual_startup_metadata_v1'
        and type(pid) is int and pid > 1 and row['start_ticks'] == ops.start_ticks(pid)
        and pid in ops.cgroup_pids(owner['control_group'])
        and row['invocation_id'] == owner['invocation_id'] and row['boot_id'] == BOOT
        and any(line.split(':', 2)[-1] == owner['control_group'] for line in row['cgroup'].splitlines())
        and row['declared_CUDA_VISIBLE_DEVICES'] == '0', 'Actual startup process/boot/invocation/cgroup')
    binding = row['private_startup_binding']
    require(binding['manifest_path'] == str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')
        and binding['manifest_sha256'] == manifest_sha and binding['admission'] == manifest['private_actor_startup']['admission']
        and binding['original_actor_argv'] == manifest['actor_argv'] and binding['source_transform'] == provenance,
        'Exact startup source/manifest binding')
    require(row['policy_version'] == 'base' and row['selected_layer'] == 5
        and row['native_library']['path'] == native['path']
        and row['native_library']['stat'] == native['stat']
        and row['native_library']['root_digest'] == native['sha256'] and row['native_library']['mappings']
        and row['first_actual_M1_input_or_output_captured'] is False and row['serving_M1_calibration_eligible'] is False,
        'Native startup metadata scope')
    require([r['name'] for r in row['projections']] == ['gate_up_proj', 'down_proj']
        and [(r['N'], r['K']) for r in row['projections']] == [(43008,5376),(5376,21504)]
        and all(r[k]['device_type'] == 'cuda' and r[k]['device_index'] == 0 for r in row['projections'] for k in ('prepared_q','prepared_scales','reusable_workspace')),
        'Exact serving projection shapes/device')
    matches = [uuid.strip() for line in compute_apps.splitlines() if len(parts := line.split(',')) == 2
        for uuid, recorded in [parts] if recorded.strip() == str(pid)]
    require(matches == [GPU_UUID], 'Actual startup PID joins only admitted GPU0 UUID')


def run(permit_ref):
    runtime_support().cleanup_API_preflight()
    started = time.monotonic(); a = authority(); old = a.load(a.PRIOR, a.PRIOR_SHA)
    raw, actual_permit = old.metadata(Path(permit_ref['path']), permit_ref['sha256']); require(actual_permit == permit_ref, 'Exact root permit')
    plan = json.loads(raw)
    raw, prep_ref = old.metadata(PREPARATION); prep = json.loads(raw)
    permit_gate(plan, prep, prep_ref)
    require(os.sched_getaffinity(0) == {plan['parent_CPU_affinity']}, 'Exact parent CPU')
    for name in ('independent_parent_review','startup_admission','root_current_boot_authority_review','native_library_hash','lease_and_availability_authority'):
        raw, ref = old.metadata(Path(plan[name]['path']), plan[name]['sha256']); require(ref == plan[name], 'Root provider changed')
        row = json.loads(raw)
        if name in ('independent_parent_review','root_current_boot_authority_review'): require(row['source_review_passed'] is True, 'Source review passed')
        if name == 'independent_parent_review': require(all(row['reviewed_source_sha256'].get(k) == v for k,v in prep['source_sha256'].items()), 'Complete published parent source review')
        if name == 'startup_admission': startup = row
        if name == 'native_library_hash':
            native = row
            require(row['schema'] == 'root_native_library_currentboot_identity_v1' and row['passed'] is True
                and row['boot_id'] == BOOT and row['full_hash_passes'] == 1 and row['read_bytes'] == row['stat'][2], 'Actual current-boot native full hash')
        if name == 'lease_and_availability_authority': require(row['root_authorized_once'] is True
            and row['GPU_indices'] == [0] and row['GPU_UUIDs'] == [GPU_UUID] and row['ports'] == [plan['port']]
            and row['child_CPU_affinity'] == plan['child_CPU_affinity']
            and row['exclusive_GPU0_queue_reservation_held_until_terminal'] is True, 'Current root queue/lease availability admission')
    require(startup['root_native_library'] == dict(path=native['path'],stat=native['stat'],sha256=native['sha256']), 'Exact startup native hash binding')
    require(Path('/proc/sys/kernel/random/boot_id').read_text().strip() == BOOT, 'Same admitted kernel boot')
    assembly = a.load(a.ASSEMBLY, a.ASSEMBLY_SHA)
    manifest_path = Path(plan['sealed_manifest']['path']); raw, manifest_ref = old.metadata(manifest_path, plan['sealed_manifest']['sha256'])
    require(manifest_ref == plan['sealed_manifest'], 'Exact sealed manifest')
    manifest = json.loads(raw)
    require(manifest['private_actor_startup']['admission'] == plan['startup_admission'], 'Exact root startup admission')
    req = manifest['resource_request']; out = manifest_path.parent
    require(req['gpu_uuids'] == [GPU_UUID] and req['physical_gpu_indices'] == [0]
        and req['ports'] == [plan['port']] and req['cpu_threads'] == 2 and req['host_ram_peak_gib_estimate'] == 49
        and req['host_ram_reserve_gib'] == 0 and req['docker_slots'] == 0 and req['disk_free_min_gib'] == 50
        and req['per_gpu_peak_vram_gib_estimate'] == 27.85 and req['per_gpu_reserve_gib'] == 2
        and req['disk_output_quota_gib'] == 16 and req['timeout_seconds'] == 180 and req['timeout_stop_seconds'] == 90,
        'Original owned GPU/port/CPU/RAM/disk request')
    for name, digest in prep['source_sha256'].items(): require(manifest['source_sha256'].get(name) == digest, 'Parent source missing from sealed manifest')
    require(manifest['source_sha256'].get(str(PREPARATION.relative_to(ROOT))) == prep_ref['sha256'], 'Parent preparation self pin')
    require(old.stat_identity(Path(native['path'])) == native['stat'], 'Current native library stat')
    checked_manifest, _ = assembly.manifest_gate(manifest_path)  # Actual header/source preflight only under --execute/root permit.
    require(checked_manifest == manifest, 'Exact unchanged original source/model preflight')
    require(time.monotonic() - started <= 5, 'Bounded prelaunch phase')
    own = ownership(); ops = own.Ops(); owner = None; released = False
    lease = ModuleType('_bounded_startup_original_lease'); lease.__file__ = str(LEASE)
    exec(compile(lease_tree(), str(LEASE), 'exec'), lease.__dict__)
    lease.systemd_command = lambda m: a.owned_startup_command(m, plan['child_CPU_affinity'])
    attempt = out / 'startup-parent-attempt-v1.json'
    own.create(attempt, dict(root_permit=permit_ref,manifest=manifest_ref,started_utc=own.datetime.now(own.timezone.utc).isoformat()))
    signal.setitimer(signal.ITIMER_REAL, max(0.001, 280-(time.monotonic()-started)))
    try:
        allowed = [manifest['command'][2:], manifest['actor_argv'], [str(ROOT/'benchmarks/.venv/bin/python'), *manifest['actor_argv']]]
        lease.launch(manifest_path)
        inner = json.loads((out/'launch.json').read_text()); require(inner['returncode'] == 0 and inner['argv'] == a.owned_startup_command(manifest, plan['child_CPU_affinity']), 'Exact literal bounded launch')
        invocation = own._returned_invocation(manifest['unit'], inner['stderr'])
        owner = own.identity(ops, manifest['unit'], allowed, invocation=invocation); owner['allowed_cmdlines'] = allowed
        own.create(out/'startup-parent-owned-v1.json', owner)
        witness = None; metadata_bytes = 0
        while time.monotonic() < started + 140:
            own.identity(ops, manifest['unit'], allowed, invocation=owner['invocation_id'])
            paths = list((out/'startup').glob('resident-decode-startup-*-*.json'))
            require(len(paths) <= 1, 'One startup export; retain ambiguous outputs')
            if paths:
                path = paths[0]; info = path.lstat()
                require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600 and info.st_uid == os.getuid()
                    and not path.is_symlink() and path.resolve() == path and info.st_size <= 65536, 'Private bounded startup export')
                raw = runtime_support().content_read(path,info); metadata_bytes += len(raw); require(metadata_bytes <= 2**20, 'Bounded startup metadata attempts')
                if raw.endswith(b'\n'):
                    require(runtime_support().content_identity(path.lstat()) == runtime_support().content_identity(info), 'Stable completed startup export'); row = json.loads(raw)
                    apps = ops.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],timeout=8)
                    require(apps.returncode == 0 and len(apps.stdout.encode()) <= 65536, 'Bounded actual UUID/PID query')
                    witness_gate(row, owner, manifest, native, ops, apps.stdout, manifest_ref['sha256'], assembly.provenance(assembly.TARGET))
                    witness = dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()); break
            require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) <= 16*2**30, 'Sampled artifact envelope')
            time.sleep(0.25)
        require(witness is not None, 'Actual original owned startup witness before diagnostic request')
        request_capture=runtime_support().request_and_capture(assembly,ops,owner,row,witness,manifest,out,owner_gate=lambda:own.identity(ops,manifest['unit'],owner['allowed_cmdlines'],invocation=owner['invocation_id']),ready_deadline=started+140)
        cleanup_function(lease, own, ops)(owner, out); released = True
        result = dict(schema='grpo31_original_K6_native_M2_private_runtime_parent_result_v1',request_capture=request_capture,root_permit=permit_ref,manifest=manifest_ref,owner=owner,
            startup_witness=witness,startup_witness_earned=witness is not None,actual_GPU_UUID_owner_join_verified=witness is not None,
            terminal_cleanup_verified=True,lab_lease_reconciled=True,HTTP_ready_tested=True,serving_M1_calibration_eligible=False,
            full_startup_fit_qualified=False,whole_GRPO_cycle_qualified=False,wall_seconds=time.monotonic()-started,metadata_bytes=metadata_bytes)
        own.create(out/'startup-parent-result-v1.json', result)
        return result
    except BaseException as exc:
        if owner is not None and not released:
            try: cleanup_function(lease, own, ops)(owner, out); released = True
            except BaseException: pass
        own.create(out/'startup-parent-failure-v1.json', dict(error=repr(exc),root_permit=permit_ref,owner=owner,
            terminal_cleanup_verified=released,lease_release_permitted=released,unknown_owner_never_signaled=owner is None))
        raise
    finally: signal.setitimer(signal.ITIMER_REAL, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--execute',action='store_true')
    parser.add_argument('--permit'); parser.add_argument('--permit-sha'); args = parser.parse_args()
    if not args.execute:
        require(not args.permit and not args.permit_sha, 'Default-off has no runtime inputs')
        print(json.dumps(dict(status='DEFAULT_OFF_BOUNDED_PRIVATE_STARTUP_PARENT',GPU_service_queue_actions=0))); return
    require(args.permit and Path(args.permit).is_absolute() and args.permit_sha, 'Absolute root permit and digest')
    old = authority(); helper = old.load(old.PRIOR,old.PRIOR_SHA); _, ref = helper.metadata(Path(args.permit),args.permit_sha)
    print(json.dumps(run(ref),indent=2))


if __name__ == '__main__': main()
