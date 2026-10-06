"""Recover an actor ID after the runner's automatic Docker removal."""

import hashlib
from pathlib import Path
import re


def actor_ids(manifest, receipt):
    ids = receipt.get('owned_container_ids')
    if not isinstance(ids, list):
        raise RuntimeError('Original actor ID receipt unavailable')
    if ids:
        return ids, {'method': 'original_cleanup_receipt'}
    artifact = Path(manifest['resource_request']['artifact_root'])
    command = manifest.get('runner_argv')
    if (not isinstance(command, list) or receipt.get('runner_argv') != command
            or '--output-dir' not in command
            or command[command.index('--output-dir') + 1] != str(artifact / 'episode')):
        raise RuntimeError('Original runner output directory differs')
    log = artifact / 'runner.log'
    raw = log.read_bytes()
    text = raw.decode()
    ids = re.findall(r'Started container\s+(minisweagent-[a-z0-9]+)\s+with ID\s+([0-9a-f]{64})(?![0-9a-f])', text)
    compact = re.sub(r'\s+', '', text)
    if (len(ids) != 1 or str(artifact / 'episode/workspace') not in compact
            or 'gemma-swe-sandbox:public' not in compact):
        raise RuntimeError('Original runner actor identity is missing or ambiguous')
    return [ids[0][1]], {'method': 'original_runner_log_after_automatic_removal',
        'runner_log_sha256': hashlib.sha256(raw).hexdigest(),
        'actor_name': ids[0][0], 'workspace_bind': str(artifact / 'episode/workspace')}
