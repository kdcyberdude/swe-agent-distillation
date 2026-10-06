"""Opt-in cgroup disappearance retry; original ownership/stop logic stays intact."""
import qatservicev90_eval_parent_support_v1 as original


class RetirementRaceOps(original.Ops):
    def cgroup_pids(self, cgroup: str) -> set[int]:
        for attempt in range(2):
            try:
                return super().cgroup_pids(cgroup)
            except FileNotFoundError as error:
                if attempt:
                    # The original bounded terminal loop already retries this.
                    # No empty-membership claim follows a failed scan.
                    raise RuntimeError('Cgroup changed during both membership scans; retry exact terminal proof') from error
