def preflight(path):
    path = Path(path).resolve()
    manifest = controls.read_json(path)
    require(LAB / 'experiments' in path.parents and manifest.get('kind') == 'k6_engineering_restore_only_parent_manifest_v26' and re.fullmatch('K6ENGINEERINGRESTOREONLY26', manifest.get('id', '')) and (path.parent.name == manifest['id']) and (manifest.get('unit') == f'grpo-lab-{manifest['id'].lower()}.service') and (manifest.get('root_restore_evaluation_authorized') is True) and (manifest.get('optimizer_steps') == 0) and (manifest.get('optimizer_admission') is False), 'explicit root zero-step restore-only admission required')
    pins = manifest['source_sha256']
    for relative in pins:
        controls.pinned(ROOT / relative, pins)
    controls.pinned(__file__, pins)
    source = controls.read_json(controls.pinned(SOURCE_RECORD, pins))['source_sha256']
    require(all((pins.get(relative) == sha for relative, sha in source.items())), 'unchanged serial9 source scope required')
    proof = controls.read_json(controls.pinned(manifest['checkpoint_full_hash_proof'], pins))
    stat = (ROOT / proof['model_path']).stat()
    require(proof.get('actual_full_sha256') == controls.CHECKPOINT_SHA and (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) == tuple((proof[key] for key in ('device', 'inode', 'size_bytes', 'mtime_ns'))), 'full QAT checkpoint identity differs')
    import qatrecomputed_engineering_update_v26 as learner
    update = Path(manifest['update_dir']).resolve()
    require(LAB / 'experiments' in update.parents and update.is_dir() and (not update.name.endswith('.partial')), 'published immutable update directory required')
    metadata = controls.read_json(controls.pinned(update / 'training_state.json', pins))
    prepared = controls.pinned(manifest['prepared_rollouts'], pins)
    provenance = controls.pinned(manifest['prepared_provenance'], pins)
    prepared_sha = controls.digest(prepared)
    checkpoint_identity(metadata, source, learner.CONTRACT, prepared_sha)
    require(metadata['runtime_contract']['prepared_sha256'] == prepared_sha and metadata['runtime_contract']['provenance_sha256'] == controls.digest(provenance) and (metadata['runtime_contract']['next_policy_version'] == metadata['policy_version']) and (metadata['runtime_contract']['maximum_segment_tokens'] == 32768), 'consumed genuine preparation differs from published update')
    learner.verify_preparation(prepared, provenance, controls.CHECKPOINT_SHA)
    rollouts = learner.validate_rollouts(prepared, 'base', controls.CHECKPOINT_SHA, 32768)
    require(any(learner.old.resum.rollout_advantages(rollouts).values()), 'zero-variance group cannot produce an update')
    learner.old.resum.verify_adapter_manifest(update, metadata['adapter_sha256'])
    for name in ('adapter_model.safetensors', 'adapter_manifest.json', 'adapter_config.json'):
        controls.pinned(update / name, pins)
    adapter_config = controls.read_json(update / 'adapter_config.json')
    require(adapter_config.get('r') == 32 and adapter_config.get('lora_alpha') == 64 and (adapter_config.get('lora_dropout') == 0) and (adapter_config.get('target_modules') == ['q_proj', 'v_proj']) and (Path(adapter_config.get('base_model_name_or_path', '')).resolve() == learner.BASE.resolve()) and (controls.read_json(update / 'adapter_manifest.json').get('adapter_dtype') == 'bfloat16'), 'exported BF16 rank32 adapter configuration differs')
    audit_reference = controls.read_json(controls.pinned(update / 'update-rank0.json', pins))['parity']
    for rank in range(6):
        report = controls.read_json(controls.pinned(update / f'update-rank{rank}.json', pins))
        parity = report.get('parity', {})
        require(report.get('rank') == rank, 'Allsix engineering rank identities required')
        require_engineering_report(report, metadata, source, pins, rollouts, audit_reference)
        for name, sha in metadata['rank_state_sha256'][str(rank)].items():
            require(controls.digest(controls.pinned(update / f'{name}-rank{rank}.pt', pins)) == sha, 'saved optimizer/RNG state changed')
    return (manifest, metadata, rollouts[0].segments[0])
