"""Linux BOOTTIME start-time conversion for /proc/PID/stat field 22.

Python 3.12 on this host lacks time.CLOCK_BOOTTIME, but Linux clock ID 7 is
CLOCK_BOOTTIME (include/uapi/linux/time.h). The venv uses the same kernel ABI.
"""
from __future__ import annotations

import os
import sys
import time


LINUX_CLOCK_BOOTTIME = 7


def process_start_epoch_ns(start_ticks: int, *, wall_ns: int | None = None,
                           boottime_ns: int | None = None, hz: int | None = None) -> int:
    if sys.platform != "linux":
        raise RuntimeError("Linux CLOCK_BOOTTIME is required")
    if type(start_ticks) is not int or start_ticks < 0:
        raise ValueError("invalid /proc start ticks")
    if wall_ns is None:
        wall_ns = time.time_ns()
    if boottime_ns is None:
        boottime_ns = time.clock_gettime_ns(LINUX_CLOCK_BOOTTIME)
    if hz is None:
        hz = os.sysconf("SC_CLK_TCK")
    if (type(wall_ns) is not int or type(boottime_ns) is not int or
            type(hz) is not int or wall_ns <= 0 or boottime_ns < 0 or hz <= 0):
        raise ValueError("invalid clock or tick rate")
    return wall_ns - boottime_ns + start_ticks * 1_000_000_000 // hz
