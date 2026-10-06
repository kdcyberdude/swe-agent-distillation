def _typed_admission_base(args):
    if os.environ.get('QAT_LAB_GPU_LEASE') != '1' or os.environ.get('CUDA_VISIBLE_DEVICES') != '0,1,2,3,4,5' or os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID' or (not re.fullmatch('[0-9a-f]{32}', os.environ.get('INVOCATION_ID', ''))):
        raise ValueError('Original parent-issued six-GPU lease identity is required')
    source = json.loads(SOURCE_RECORD.read_text())['source_sha256']
    if not source or any((old.file_sha256(ROOT / p) != h for p, h in source.items())):
        raise ValueError('Candidate source changed')
    registry = json.loads(ADMISSIONS.read_text())
    record = registry.get('admissions', {}).get(str(args.output.resolve()))
    if registry.get('kind') != 'genuine_K6_engineering_admissions_v26' or not isinstance(record, dict) or record.get('status') != 'approved' or (record.get('source_sha256') != source) or (record.get('runtime_contract') != runtime_contract(args)):
        raise ValueError('No matching new parent learner admission')
    needed = {'tiled_cuda', 'genuine_behavior_provenance', 'resources', 'engineering_decision'}
    if not args.backward_only:
        needed.add('backward32k')
    links = record.get('prerequisites', {})
    if set(links) != needed or any((not isinstance(x, dict) or set(x) != {'path', 'sha256'} or old.file_sha256(Path(x['path'])) != x['sha256'] for x in links.values())):
        raise ValueError('Required independently reviewed raw prerequisites changed')
    link = record.get('independent_review', {})
    if set(link) != {'path', 'sha256'} or old.file_sha256(Path(link['path'])) != link['sha256']:
        raise ValueError('New independent review is missing or changed')
    review = json.loads(Path(link['path']).read_text())
    if review.get('kind') != 'genuine_K6_engineering_update_v26_review' or review.get('status') != 'pass' or review.get('source_sha256') != source or (review.get('runtime_contract') != runtime_contract(args)) or (review.get('prerequisite_sha256') != {k: v['sha256'] for k, v in links.items()}):
        raise ValueError('Review does not bind this source, input and execution mode')
    state = json.loads((ROOT / 'grpo_workstation_lab/orchestration/state.json').read_text())
    lease = next((x for x in state['active_lab_jobs'] if x['id'] == record.get('run_id')), None)
    manifest = Path(record.get('launcher_manifest_path', ''))
    unit = record.get('unit', '')
    live = dict((line.split('=', 1) for line in subprocess.check_output(['systemctl', '--user', 'show', unit, '-p', 'MainPID', '-p', 'ActiveState', '-p', 'InvocationID'], text=True).splitlines()))
    if lease is None or lease['unit'] != record.get('unit') or lease['gpu_uuids'] != [g['uuid'] for g in json.loads((ROOT / 'grpo_workstation_lab/inventory/hardware.json').read_text())['gpus'][:6]] or (old.file_sha256(manifest) != record.get('launcher_manifest_sha256')) or (live.get('ActiveState') != 'active') or (live.get('MainPID') != lease['main_pid_at_launch']) or (live.get('InvocationID') != os.environ['INVOCATION_ID']) or (live.get('InvocationID') != record.get('invocation_id')) or (not Path('/proc/self/cgroup').read_text().strip().endswith('/' + lease['unit'])):
        raise ValueError('Original lease/cgroup/launcher ownership differs')
    return record
