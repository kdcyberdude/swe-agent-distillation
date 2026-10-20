# Rejected measurement-window profile; complete evidence retained

The original independent CPU audit exited 1 at its unchanged requirement that
the complete capture fall inside the measured window. The capture began
7.637778 seconds before measurement and ended 2.637205 seconds before it. The
clock join error was 681 ns. This is late-warmup diagnostic data; it cannot
qualify the intended post-warmup profile or a performance best.

The timer started before collector/fork setup, so waiting warmup+45 seconds
did not identify the actual measurement start. The corrected, separately
CPU-tested entry waits on the recorded window and requests once at start+20.
The original controller, rejected audit, native sources and capture remain intact.

The forensic CPU job exited 0. Both original and failure record namespaces,
all 1,655 completed/partial attempts, 3,310 snapshots and 36,104 payloads
(1,670,951,201 bytes) passed SHA256/length verification. The original failed
audit's source snapshots, log and receipt are retained alongside the successful
forensic archive. Raw profiler artifacts remain on Alex with hash manifests.
No quality, sustained MFU, full-32K occupancy or equivalent-quality cost claim
follows from this run.
