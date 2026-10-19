# NVMe reproduction controls and targeted firmware update — V176

The affected Samsung 990 PRO, serial `S7DPNJ0X136435N` (`/alex`), was updated
from `4B2QJXD7` to `8B2QJXD7`. The root SSD, serial `S7DPNJ0X136472K`, remains
on `4B2QJXD7`. Selected code/configuration files were backed up and verified
before the update, then verified against the same manifest after activation.

The BMC voltage symptom is reproducible without vLLM and persists after the
firmware update. The original NVMe controller disappearance has **not** been
reproduced in the completed controls below. Neither a vLLM defect nor an
electrical root cause has been established. The original ADK replay stopped
at94.75°C CPU temperature after about35s of observed task execution, before
its intended ten-minute interval. Normal benchmark dispatch remains paused.

## Authorization and scope

The user authorized maximum GPU Fryer/CPU controls, reproduction of the
original failure, and a careful firmware update of only the failing SSD.
They subsequently limited backup scope to important code/configuration,
excluding datasets, obsolete checkpoints, and training/resume state.

Physical GPUs0–5 were admitted under the existing exclusive UUID leases.
GPU6 and unrelated services were excluded. CPU-only and combined stress used
46 workers under the explicit maximum-load authorization, reserving logical
CPUs46/47 for monitoring. Inference retained the original24-CPU allocation.
No BIOS update, PSU rewiring, host reboot, disk formatting, or source-data
deletion was performed.

## Completed hardware controls

All listed controls kept both NVMe controllers live. Read stress used eight
direct block-device readers with read-only device access; no raw writes were
issued. The minimum voltages are BMC readings, not calibrated measurements.

| Control | Observed load/result | Minimum3.3V /5V |
| --- | --- | --- |
| CPU only,46 workers |60s completed;99.95% host CPU; verification passed |3.216 /4.752V |
| GPU Fryer,6 GPUs |60s workload completed;3,148W maximum board power;46.1s sampled with all6 GPUs at full demand |3.088 /4.656V |
| Fryer +46 CPU workers |24.4s sampled simultaneous full GPU and >90% CPU; stopped at90°C CPU |3.072 /4.632V |
| SSD read only |60s completed; sampled6.197GiB/s; highest SSD sensor68.85°C |3.120 /4.752V |
| Fryer + SSD reads, old firmware |Stopped at3.040V;5090s still initializing, aggregate GPU power1.56kW |3.040 /4.656V |
| Same Fryer + SSD control, new firmware |Stopped again at3.040V before full six-GPU load |3.040 /4.656V |

Sources: [hardware comparison](hardware_comparison.json),
[completed-control comparison](completed_control_comparison.json), and the
per-run `plan.json`, `summary.json`, `samples.jsonl`, kernel and load logs.
The CPU/GPU durations differ and include startup where documented; these are
bounded fault-isolation controls, not endurance qualifications. The measured
GPU power does not include the CPU, motherboard, PSU losses, or other loads.

These results demonstrate that vLLM is unnecessary for the voltage symptom.
They do not prove that the voltage reading caused any earlier NVMe outage,
or that total PSU wattage is adequate at every connector/rail/transient.
Earlier individual-GPU controls narrowed the strongest BMC response to
GPUs2/3; see [V175](../nvme_power_diagnosis_v175/README.md). Actual PSU wiring
was not observable in software.

## vLLM controls

The stock/custom comparison kept the same pinned vLLM image, QAT model,
DP6/TP1,32K ceiling,128 sequences per rank,8192 batched tokens, six API
workers and async scheduling. Stock removes the two custom scheduler/worker
hook arguments. Synthetic traffic has768 lanes,8192 prompt tokens and512
maximum generated tokens. Request/response bytes and interrupted requests
remain retained. These calls do not establish task accuracy or MFU.

| Run | Observed inference | Result |
| --- | ---: | --- |
| `stock_vllm6_v2` |71.1s,532 completed calls |Stopped at GPU4=83°C; no NVMe outage |
| `hooks_vllm6_v1` |96.0s,1,045 completed calls |Stopped at3.040V; confounded by concurrent backup-size inventory reads |
| `hooks_vllm6_v2` |120.07s client interval,1,362 completed calls |Completed; zero request errors;768 calls cancelled at boundary; no NVMe outage |
| `post_firmware_hooks600_gpu4_350_v1` |148.1s observed,1,894 completed calls |Planned600s, stopped at CPU90.25°C; no NVMe outage |

The confounded run is retained but cannot implicate the hooks. The clean
custom-hook control reached the same3.088V/4.656V minima as stock and Fryer.
The post-update synthetic run temporarily capped GPU4 at350W; its finally
handler restored450W, with before/after receipts. It is **not** a completed
600-second test or a matched firmware comparison.

The original V165 ADK replay uses the original480s warmup +120s measurement,
768 task lanes, setup admission, model, hooks, sampling and power limits.
All248 original source pins were verified. Only output/prepared directories
and a copied compaction-state path were redirected. This includes repository
setup/tool/grading traffic missing from the synthetic controls. See
`post_firmware_original_adk_v1/plan.json` and its final run receipts.

The replay stopped at94.75°C CPU temperature after34.97s of sampled campaign
activity. Both controllers remained live; voltage minima were3.120V/4.704V.
Only four provider-call starts and no completed provider responses were
retained. After the guard removed the container, the original host controller
continued generating task-launch failures during its60s shutdown grace
period, then was killed. All22,576 partial/error episode snapshots are
retained; that count does not represent successful tasks or inference.
See [closed audit](post_firmware_original_adk_v1/closed_audit.json) and
[episode index](post_firmware_original_adk_v1/episode_retention.json).
The planned480s warmup and120s measurement were not reached. This interrupted
replay cannot establish that the firmware fixed the prior controller loss.

## Firmware and backup evidence

The private backup at `/wdc/nvme-firmware-backup-20261018-v176` contains
181,693 selected entries and12,019,580,609 file bytes. Regular files were
SHA-256 verified; symlink targets were preserved without following them.
Git metadata was retained for29 discovered project repositories, excluding
LFS content. It is not a full-disk backup. Private configuration contents
and the detailed inventory are not copied into these public inference
records. See [pre-update receipt](compact_backup_verified.json) and
[post-update verification](post_update_verified.json).

Before updating, the paused queue service was stopped, open-file inspection
confirmed no writers, `/alex` was unmounted, and a native `e2fsck -fn` finished
all five passes with exit0. The earlier host-library filesystem-check attempt
crashed in userspace; both logs are retained. No filesystem repair was run.

The official Samsung ISO and extracted payload hashes are recorded in
`firmware_source.json` and `firmware_plan.json`. Only the target NVMe device
nodes were exposed to the vendor updater after a serial assertion. The
vendor shell launcher was excluded because it automatically reboots. The
first interactive attempt stopped for missing `unzip`; the corrected attempt
reported completion. Both transcripts remain retained. A target-only NVMe
controller reset activated8B2QJXD7 while `/alex` was unmounted. No host reboot
was needed. `/alex` was mounted read-only for post-update backup verification,
then returned to read-write operation.

Post-activation SMART reported zero critical warnings and media errors on
both SSDs; unsafe-shutdown counters did not increase. The target's error-log
entry count changed from0 to1; that entry has status0, `Successful Completion`,
and is retained as the new baseline rather than described as an empty log.
Final post-load checks agree with this baseline, with no increase in either
SSD's unsafe-shutdown count and APST still disabled on both. Kernel storage
records contain the intentional reset/remounts and one earlier container
device-permission mount failure; no spontaneous NVMe disappearance or I/O
failure occurred. See [final health](final_health/collection.json).

Samsung lists7B2QJXD7 as addressing intermittent non-recognition/blue-screen
symptoms and8B2QJXD7 as improving read stability. This made the update relevant;
it does not prove that this machine's previous failures had that cause.
[Samsung release notes](https://semiconductor.samsung.com/consumer-storage/support/tools/).

## Guard policy and limits

The user-authorized maximum-load controls retain nominal-voltage excursions
as warnings and stop at3.3V<3.05V,5V<4.5V,12V<11.4V, SSD>=70°C,
DIMM>=78°C, GPU>=83°C, missing/stale telemetry, non-live NVMe, or matching
kernel errors. These abort values are not acceptable operating-voltage claims.
The initial CPU guard was90°C. Only the original ADK replay uses94°C, one
degree below AMD's documented95°C maximum for the7965WX;
[AMD specification](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen-threadripper-pro/amd-ryzen-threadripper-pro-7000-wx-series/amd-ryzen-threadripper-pro-7965wx.html).
No voltage guard was lowered to force a controller failure.

BMC samples are sequential and approximately one second apart; they cannot
resolve brief transients. The NCT6798 `in3` channel stayed3264mV, but its board
mapping and freshness are unverified, so it neither confirms nor disproves
the BMC readings. Historical BMC/host time offsets changed across boots;
the old SEL correlation must not be treated as proof of causation.

Distinguishing PSU regulation, a cable/splitter/connector/ground drop, and a
BMC sensing error requires measurement at the PSU output and motherboard
input under the same bounded load. Software cannot supply those measurements.
The firmware update has not removed the independently reproduced voltage
symptom. Normal benchmark work remains paused pending recovery qualification.

Forensic records are written to the root SSD so an `/alex` outage cannot
destroy the diagnostic log. Runtime workspaces/caches and vendor media stay
on `/alex/gemma_swe_artifacts/hardware_diagnostics/nvme_reproduction_20261018_v176`.
Completed evidence is mirrored there under `retained_evidence`, with a
SHA-256 manifest. Large synthetic model-call files are retained in ordered
64MiB parts in Git-compatible storage; each run's model-call manifest records
the original byte count and hash. Unsplitted originals remain on `/alex`.
The queue service was restored after maintenance with its `PAUSED` marker
intact; GPU power limits match their original defaults.
