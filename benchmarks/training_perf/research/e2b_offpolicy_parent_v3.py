"""Pinned V2 lifecycle with the exact published snapshot collector binding."""
from pathlib import Path

from e2b_offpolicy_admission_v1 import load, require, sha

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'e2b_offpolicy_parent_v2.py'
SOURCE_SHA = '90097d3e2f2d9141879177d365a8f0b13e11c523db74215aa213c4a0d3e46107'
EPISODE = HERE/'e2b_public_episode_v2.py'
EPISODE_SHA = '6a5418398804b145c14f8dc7859b8860aa128edaa6c48112fa0ea834ccc55cb8'


def collector_run(packet, attempt, output):
    require(sha(EPISODE) == EPISODE_SHA, 'Exact published snapshot collector changed')
    episode = load(EPISODE, '_e2b_offpolicy_snapshot_episode')
    from e2b_public_episode_worker_v2 import prepared as original_collector
    from e2b_offpolicy_learner_v1 import core, preflight
    original = original_collector()
    original.core, original.preflight, original.collect_attempt = core, preflight, episode.collect_attempt
    return original.run(packet, attempt, output)


def prepared():
    require(sha(SOURCE) == SOURCE_SHA, 'Immutable tokenize-repaired V2 parent changed')
    basis = load(SOURCE, '_e2b_offpolicy_snapshot_basis')
    code = basis.module_source()
    require(code.count('e2b_prospective_offpolicy_parent_v2') == 2, 'Original parent version seams changed')
    code = code.replace('e2b_prospective_offpolicy_parent_v2', 'e2b_prospective_offpolicy_parent_v3')
    namespace = {'__name__': '_e2b_offpolicy_parent_v3', '__file__': str(Path(__file__).resolve()),
                 'ROUTE_BEFORE': basis.ROUTE_BEFORE, 'ROUTE_AFTER': basis.ROUTE_AFTER}
    exec(compile(code, str(SOURCE)+':published-snapshot-collector', 'exec'), namespace)
    namespace['collector_run'] = collector_run
    runtime = namespace['prepared'](); original_admission = runtime.admission
    def admission(packet):
        require(all(packet['source_sha256'].get(str(path)) == sha(path)
                    for path in (Path(__file__).resolve(), SOURCE, EPISODE, HERE/'e2b-fastapi14301-upstream-commit-v1.json')),
                'Complete exact snapshot/parent/upstream source pins required')
        return original_admission(packet)
    runtime.admission = admission
    runtime.main.__globals__['admission'] = admission
    return runtime


if __name__ == '__main__':
    prepared().main()
