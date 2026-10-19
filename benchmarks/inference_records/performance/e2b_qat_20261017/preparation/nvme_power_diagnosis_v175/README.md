# NVMe outage investigation: guarded voltage reproduction

2026-10-18 UTC. **The BMC voltage symptom reproduced; the NVMe outage did not.**
The GPU queue remains paused. This investigation has not established an
electrical root cause or a durable fix, and does not qualify resumed inference.

## Findings

The machine reports ASUS Pro WS WRX90E-SAGE SE, BIOS 0901, BMC 2.1.21, and two
Samsung 990 PRO 4 TB drives on firmware 4B2QJXD7. `/alex` is serial
`S7DPNJ0X136435N` at PCI `0000:8a:00.0`; the root drive is serial
`S7DPNJ0X136472K` at `0000:8b:00.0`. The user reports three PSUs, a splitter,
600/900 mm GPU risers, and a Super Flower Platinum 2000 W motherboard PSU
also feeding two 4090s. Exact splitter wiring, PSU model code, and GPU-to-PSU
mapping cannot be established from the available software inventory.

The latest earlier outage occurred at 07:17:18 UTC with NVMe APST and PCIe ASPM
disabled. The controller disappeared, reset failed, and ext4 became read-only.
An external restart at approximately 08:06:50 UTC restored both controllers.
The acting agent did not reboot, flash firmware, reset a controller, or repair
a filesystem. The earlier outage is retained in
[V168](../storage_failure_v168/audit.json); the deeper inventory is in
[V174](../nvme_root_cause_v174/).

The following are minimum **BMC-reported** values during the load phase.
Typical baseline was 3.216–3.232 V, 4.800 V, and 12.120 V. Measurements are
quantized and sequential, not calibrated simultaneous electrical measurements.

| Load | Minimum 3.3 V reading | Minimum 5 V reading | Result |
| --- | ---: | ---: | --- |
| Direct `/alex` SSD read, 30 s | 3.168 V | 4.776 V | Completed |
| CPU, 2 workers, 30 s | 3.216 V | 4.800 V | Completed |
| CPU, 8 workers, 30 s | 3.216 V | 4.800 V | Completed |
| CPU, 24 workers, 30 s | 3.216 V | 4.776 V | Completed |
| GPU2, RTX 4090, first attempt | 3.168 V | 4.728 V | 5 V guard stopped load |
| GPU2, RTX 4090, repeat | 3.216 V | 4.728 V | 5 V guard stopped load |
| GPU3, RTX 4090, 5 s | 3.168 V | 4.752 V | Completed |
| GPU4, RTX 4090, 5 s | 3.216 V | 4.800 V | Completed |
| GPU3 plus direct `/alex` read | 3.136 V | 4.728 V | 3.3 V guard stopped load |

All runs reported 12.120 V throughout their sampled load phases. GPU3 and GPU4
are the useful GPU comparison: sampled maxima were 380.36 W and 358.09 W;
their five-second compute loops completed 779 and 768 iterations respectively.
The GPU0/5090 pulse completed just one iteration, with sampled power only
68.63 W. It is retained but is not an equivalent loaded control. These are
sampled powers, not captured transient maxima. Aborted GPU2/combined runs
cannot be compared as completed steady workloads.

The combined run reached the 3.14 V early-stop threshold. Its 3.136 V reading
is just above the exact 3.135 V lower bound for a nominal 3.3 V ±5% range;
do not label it a demonstrated out-of-spec 3.3 V reading. The 4.728 V reading
is below the nominal 4.750 V lower bound for 5 V ±5%, subject to sensor
accuracy. Both rails recovered to 3.232 V and 4.800 V after testing. BMC
alarm thresholds are much wider (lower noncritical: 2.976 V and 4.512 V),
so a BMC `ok` status does not establish these nominal tolerances.

Both controllers remained `live`. Post-test SMART reports zero critical
warnings, media errors, and error-log entries, with no increase in unsafe
shutdown counts. The kernel scan found no new NVMe, filesystem, hardware,
or NVIDIA Xid errors. Nonempty per-run kernel logs contain a Logitech HID
protocol error and an AppArmor namespace audit, not storage failures.
Passing SMART does not exclude controller, firmware, connection, or power faults.

## What this isolates

GPU2 repeatedly caused a low 5 V sensor reading. GPU3 affected both low-voltage
readings, and adding an SSD read lowered them further. GPU4 at similar board
power and CPU-only work produced much smaller changes. The response depends
on which device is loaded, not simply aggregate system power.

This makes the power distribution or measurement path associated with those
loads a useful suspect: PSU regulation, ATX harness/splitter/contact resistance,
shared return paths, motherboard distribution, or sensor reference/accuracy.
It does not identify which component is faulty, prove that GPU2/GPU3 share
the motherboard PSU, or prove that the sensor changes caused the NVMe outages.
The separate NCT6798 `in3` channel stayed at 3264 mV; its exact board routing
has not been verified, so it neither confirms nor rules out the BMC observation.
The long GPU risers remain unverified physical components; no evidence here
establishes their signal integrity as the cause of an NVMe failure.

A 2000 W label alone does not establish small-rail voltage at the motherboard.
The manufacturer-listed SF-2000F14HP has a separate 120 W combined 3.3/5 V
rating; that exact model has not been confirmed in this host. No rail-current
measurement demonstrates overloading it. Intel's ATX guidance describes
3.3 V remote sensing to compensate cable drop at the main connector. These
are reasons to measure the path, not reasons to condemn the PSU.
[Super Flower specification](https://super-flower1.e-goodnews.com.tw/product-data.php?lang=en&productID=67),
[Intel remote-sensing guidance](https://edc.intel.com/content/www/us/en/design/ipla/software-development-platforms/client/platforms/alder-lake-desktop/atx-version-3-0-multi-rail-desktop-platform-power-supply-design-guide/2.0/2.1a/remote-sensing-recommended/).

The older SEL correlation needs a clock qualification. The previous boot's
BMC clock was observed four hours behind UTC, whereas this boot's BMC clock
matches UTC. Boot/version-change events also show that one fixed four-hour
correction cannot safely be applied across all history. V174's historical
correlation is retained as originally calculated, but it does not establish
that a voltage alarm preceded every outage. Current tests use host-clock
timestamps captured with each sensor sample.

## Remaining fault-isolation work

The next decisive check requires physical access and an independent meter or
scope. Software cannot see the splitter topology or measure connector voltage.
An experienced hardware technician should inspect the complete supply/ground
path with all PSUs de-energized, identify the actual GPU-to-PSU wiring, and
check the ATX connector, splitter, sense lead, risers, and motherboard auxiliary
PCIe power connections against the ASUS manual. Do not substitute modular
cables between PSU models or improvise a parallel connection between outputs.
ASUS documents required auxiliary PCIe power for multiple cards and a specific
dual-PSU arrangement; the reported three-PSU wiring has not been verified
against it. [ASUS manual, printed pages 1-7, 1-11, and 2-14–2-15](https://dlcdnets.asus.com/pub/ASUS/mb/SocketsTR5/Pro_WS_WRX90E-SAGE_SE/E22564_Pro_WS_WRX90E-SAGE_SE_EM_WEB.pdf).

After inspection, measure PSU-side and motherboard-side 3.3/5 V and return
voltage under a bounded reproduction comparable to the retained GPU2 pulse.
Use suitable test equipment and accessible test points; the short software
guard is not a hardware protection system and cannot capture fast transients.

| Independent observation | Next component/path to isolate |
| --- | --- |
| Voltage falls at PSU output | PSU regulation or the load on that rail; confirm with a known-good supply and its own cables |
| PSU output stays stable, motherboard side falls | Harness, splitter, connector contacts, sense/ground path, or motherboard distribution |
| Relevant motherboard rails remain stable while BMC falls | Sensor/reference/calibration or BMC reporting; obtain ASUS guidance |
| Electrical path is stable but NVMe still disappears | SSD firmware/controller, M.2 slot/connection, and platform PCIe path |

There is also a concrete firmware lead: Samsung lists 7B2QJXD7 for intermittent
non-recognition/blue-screen issues and 8B2QJXD7 for read-operation stability.
Both installed drives are on older 4B2QJXD7. Once power is stable and backups
are verified, an explicitly scheduled firmware maintenance window is warranted.
No firmware update was applied here, and the release notes do not prove this
particular fault is firmware-caused.
[Samsung firmware release notes](https://semiconductor.samsung.com/consumer-storage/support/tools/).

ASUS also lists newer BIOS/BMC releases than those installed. The published
notes inspected do not establish a specific fix for these voltage readings;
do not treat a generic update as a demonstrated repair.
[ASUS BIOS/BMC downloads](https://www.asus.com/ca-en/supportonly/pro%20ws%20wrx90e-sage%20se/helpdesk_bios/).

Resume qualification only after the identified path is corrected, the guarded
comparison no longer shows the fault, and storage/model-integrity checks pass.
A short clean read or reboot alone is insufficient. Retest one change at a
time so the corrective action can be attributed.

## Evidence and method

- [Collection receipts](collection.json), raw SMART/error logs, PCIe/APST state,
  BMC sensors/SEL, and kernel history retain the initial read-only inventory.
- [Comparison](comparison.json) includes every run with a completed summary,
  including the initial CPU setup failure. Run directories preserve commands,
  source snapshots, timestamped sensors, kernel events, and load logs.
- [Setup failures and CPU regression receipt](setup_failures.json) preserve
  the pre-load failures and the successful 10-test guard/locking verification.
  The regression receipt is transcribed from execution output, not a fresh run.
- [Post-test receipts](post_tests/collection.json) retain fresh SMART, recovered
  idle voltages, BMC clock, and the empty storage/hardware-error kernel scan.
- [Queue status after the final load](queue_after_combined.json) records
  `paused: true`, no running jobs, released diagnostic GPU reservations, and
  the earlier orphaned V165 job. Physical GPU6 was excluded throughout.

Loads used the existing pinned local Docker image with no network, read-only
root filesystems, bounded RAM/CPU/time, and direct disk access exposed read-only.
GPU loads used one UUID at a time with the repository's shared reservations.
Early stops checked voltages, CPU/DIMM/SSD/GPU temperatures, NVMe state, kernel
errors, and stale telemetry. Sensors are sampled roughly once per second;
the guard cannot guarantee avoidance of an electrical failure between samples.

These small forensic records were first written on the surviving root drive
because `/alex` was the failing device. A hash-verified copy is also retained
under `/alex/gemma_swe_artifacts/hardware_diagnostics/nvme_power_20261018_v175/`;
the repository copy remains the evidence source if `/alex` disappears again.
