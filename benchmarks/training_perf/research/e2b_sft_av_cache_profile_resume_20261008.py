"""Profile the selected BF16 AV-cache route with the existing raw profiler."""
import hashlib
import inspect
import json
from pathlib import Path

import e2b_sft_critical_path_profile_v2_resume_20261008 as profile
import e2b_sft_critical_path_av_cache_config_resume_20261008 as cache

HERE = Path(__file__).resolve().parent
PREP = HERE / 'e2b-sft-av-cache-profile-resume-20261008-preparation-v1.json'
ADMITTED = HERE / 'e2b-sft-av-cache-profile-resume-20261008-admitted-plan-v2.json'
PROFILE_SHA = 'cc34f73fa5baa081365fa1cd4d0dab57219a9ad0dc73daec66b6486fb42d470b'
CACHE_SHA = 'c08302b67ebaf43e9f78ec6141bc9a0e312e8ed76cad14b4ca2a5613820d8050'


class AVCache:
    def __init__(self, plan, args, rank):
        self.plan, self.args, self.rank = plan, args, rank
        self.calls = 0
        self.metadata = None

    def __enter__(self):
        import selective_checkpointing
        self.module = selective_checkpointing
        self.original = self.module.configure
        profile.require('--repeats' in self.plan['sft_arguments']
                        and self.plan['sft_arguments'][self.plan['sft_arguments'].index('--repeats') + 1] == '1',
                        'One warmup and one profiled update required')
        self.module.configure = self.configure
        return self

    def configure(self, text, mode):
        self.calls += 1
        profile.require(self.calls == 1 and mode == 'mlp_window_capacity', 'Original single cache factory')
        result = (cache.configure(text, mode, self.plan['cache_source'],
                  self.plan['source_sha256'][self.plan['cache_source']])
                  if self.rank in (0, 1, 5) else self.original(text, mode))
        self.metadata = result[1]
        return result

    def __exit__(self, kind, value, traceback):
        self.module.configure = self.original
        av = self.metadata.get('attention_av_cache') if self.metadata else None
        if kind is None:
            profile.require(self.calls == 1 and self.metadata is not None, 'Actual original cache factory')
            profile.require((av is not None) == (self.rank in (0, 1, 5)), 'Original architecture cache route')
            if av is not None:
                profile.require(av['counts']['saved_calls'] == av['counts']['reused_calls'] == 70
                                and len(av['records']) == 70, 'Two passes of 35 original BF16 AV outputs')
        witness = dict(schema='e2b_selected_AV_cache_profile_context_v1', rank=self.rank,
            completed=kind is None, entry_sha256=profile.sha(__file__), plan_sha256=profile.sha(self.args.plan),
            cache_source_sha256=profile.sha(self.plan['cache_source']),
            cache_fork_sha256=hashlib.sha256(cache.fork_source(Path(self.plan['cache_source']).read_text()).encode()).hexdigest(),
            candidate_active=self.rank in (0, 1, 5), configure_calls=self.calls,
            original_configure_restored=self.module.configure is self.original,
            cache_configuration=self.metadata, original_attention_arithmetic_changed=False,
            SFT_source_instrumentation='Existing byte-invertible raw-profile annotations only')
        self.args.output.mkdir(parents=True, exist_ok=True)
        with (self.args.output / f'av-cache-profile-context-rank{self.rank}.json').open('x') as stream:
            json.dump(witness, stream, indent=2, allow_nan=False)
            stream.write('\n')


def prepared():
    for module, digest in ((profile, PROFILE_SHA), (cache, CACHE_SHA)):
        profile.require(profile.sha(module.__file__) == digest, 'Frozen profile/cache source changed')
    source = inspect.getsource(profile.main)
    before = '        wrapper.main();completed=True\n'
    after = '        with AVCache(plan, args, rank):\n            wrapper.main()\n        completed=True\n'
    profile.require(source.count(before) == 1 and after not in source, 'Exact profile cache-context seam')
    changed = source.replace(before, after, 1)
    profile.require(changed.replace(after, before, 1) == source, 'Original profiler arithmetic and annotations unchanged')
    namespace = {**vars(profile), '__file__': str(Path(__file__).resolve()),
                 'PREP': PREP, 'ADMITTED': ADMITTED, 'AVCache': AVCache}
    exec(compile(changed, __file__ + ':existing-profiler-selected-cache', 'exec'), namespace)
    return namespace['main']


if __name__ == '__main__':
    prepared()()
