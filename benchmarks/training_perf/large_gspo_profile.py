"""Bounded single-rank diagnostic profiler; never qualifies an MFU milestone."""
import json


class Profile:
    def __init__(self, plan, output):
        self.enabled = plan.get('profile', False)
        self.output, self.active = output, None
        self.stopped = False

    def start(self, torch, rank, step):
        if not self.enabled or rank != 2 or step != 0 or self.active is not None or self.stopped:
            return
        self.active = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False, profile_memory=False, with_stack=False)
        self.active.start()

    def stop(self):
        # Called on the same thread immediately after one loss.backward().
        # Persist before the next response can hit a resource guard, then
        # release profiler records before allocating its saved activations.
        if self.active is not None and not self.stopped:
            self.active.stop()
            self.stopped = True
            self.finish()

    def finish(self):
        if self.active is None:
            return
        if not self.stopped:
            self.active.stop()
        self.active.export_chrome_trace(str(self.output / 'learner-profile.json'))
        (self.output / 'learner-profile-export.json').write_text(json.dumps(dict(
            scope='Diagnostic first learner backward, including rematerialization/offload; actual overhead included',
            MFU_qualification=False, trace_complete=True,
            summary='Run large_gspo_profile_readout.py on CPU after export; avoid materializing millions of profiler events here'),
            indent=2) + '\n')
        self.active = None
