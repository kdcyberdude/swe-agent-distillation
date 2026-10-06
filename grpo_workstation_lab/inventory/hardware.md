# Workstation hardware and runtime inventory

Observed 2026-09-28 15:31–15:32 UTC with read-only, bounded host commands. Machine-readable details are in [hardware.json](hardware.json) and [software.json](software.json). This is a snapshot, not a GPU lease or a model-fit qualification.

## GPUs and links

| Physical index | UUID suffix | GPU | SM | VRAM total / free snapshot | PCIe bus | Host max / idle link | Lab allocation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `...21e4` | RTX 5090 | 12.0 | 32,607 / 32,094 MiB | `01:00.0` | Gen4 x16 / Gen1 x16 | yes |
| 1 | `...fb67` | RTX 5090 | 12.0 | 32,607 / 32,094 MiB | `02:00.0` | Gen4 x16 / Gen1 x16 | yes |
| 2 | `...b445` | RTX 4090 | 8.9 | 24,564 / 24,066 MiB | `21:00.0` | Gen4 x16 / Gen1 x16 | yes |
| 3 | `...e3dc7` | RTX 4090 | 8.9 | 24,564 / 24,066 MiB | `C1:00.0` | Gen4 x16 / Gen1 x16 | yes |
| 4 | `...cb77c` | RTX 4090 | 8.9 | 24,564 / 24,066 MiB | `C2:00.0` | Gen4 x16 / Gen1 x16 | yes |
| 5 | `...d4272011` | RTX 5090 | 12.0 | 32,607 / 31,896 MiB | `E1:00.0` | Gen4 x16 / Gen1 x16 | yes |
| 6 | `...bb134c` | RTX 4090 | 8.9 | 24,564 / 24,066 MiB | `E2:00.0` | Gen4 x8 / Gen1 x8 | **no**; outside the six-GPU allocation in `STATUS.md` |

`nvidia-smi topo -m` places all seven cards in NUMA node 0. GPU 0–1, 3–4, and 5–6 are PHB pairs; other off-diagonal pairs are NODE. `nvidia-smi topo -p2p r` and `-p2p w` report only `CNS` or `NS` off diagonal, and no NVLink edge appears. Treat multi-GPU communication as PCIe/host mediated until a leased probe measures it. The Gen1 current speed is an idle snapshot; it does not establish a loaded throughput limit. An unprivileged `lspci -Dvv` link-field probe returned no matching lines; `nvidia-smi -q` supplied the reported link data.

With a **planning assumption** of 2 GiB reserve per card, snapshot free memory minus that reserve leaves approximately 29.34, 29.34, 21.50, 21.50, 21.50, and 29.15 GiB on GPUs 0–5 respectively. These figures are **estimates**, not QAT model or 65,536-token capacity measurements. The three 5090s (0,1,5) and three 4090s (2,3,4) are sensible homogeneous candidate pools. A six-card pool is physically present but mixes SM 12.0 and 8.9 and needs kernel/layout qualification. GPU 6 is excluded. No lab GPU job is authorized by this inventory.

## CPU, memory, storage

`lscpu` reports one AMD Ryzen Threadripper PRO 7965WX socket, 24 cores, 48 logical CPUs. `numactl --hardware` reports one 0–47 CPU NUMA node. `/proc/meminfo` reports 258,947,452 KiB RAM total and 247,850,916 KiB available at the snapshot; swap totals 286,760,120 KiB. Host RAM is ample for bounded CPU preparation, but using swap for training would need a measured latency and memory plan.

`df -h` reports 717 GB available on the root NVMe filesystem containing this repo, 2.5 TB on `/alex` NVMe, 2.5 TB on `/wdc` ext4, and 1.2 TB on `/media/kd/pi` ext4. The figures are free-space snapshots; the lab has no disk quota or artifact placement lease yet.

## Software and live state

The NVIDIA driver is 595.58.03, advertises CUDA 13.2, and `nvcc` is 13.2.78. Docker client/server are 29.3.0. Benchmark `benchmarks/.venv` has PyTorch 2.13.0+cu130, Transformers 5.17.0, vLLM 0.30.0, and Triton 3.7.1. Default Anaconda Python separately has PyTorch 2.11.0+cu129, PEFT 0.17.0, TRL 0.19.1, DeepSpeed 0.16.4, and Ray 2.48.0. The agent and proxy venv versions are in `software.json`. Package presence says nothing about QAT training compatibility.

At 15:31 UTC, `nvidia-smi --query-compute-apps` returned no compute processes and `docker ps` returned no running containers. `gemma-swe-4090.service` and `gemma-swe-5090.service` were inactive; `gemma-swe-resum-extension@4090.service` was failed; the task atlas service was active. `ss -ltn` showed no listener on the queried model/proxy ports 8000, 8001, 8002, 8005, 8012, 4000, or 4001. These observations require a fresh reconciliation before a GPU lease, especially because graphics/display use and service state can change.

## Reproduction commands and limits

Core commands: `date -u +%FT%TZ`; `nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,compute_cap,driver_version,pci.bus_id --format=csv,noheader,nounits`; `nvidia-smi -q`; `nvidia-smi topo -m`; `nvidia-smi topo -p2p r`; `nvidia-smi topo -p2p w`; `lscpu`; `numactl --hardware`; `free -h`; `lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINTS`; `df -h / /alex /wdc /media/kd/pi`; `nvcc --version`; `docker version`; `docker ps`; `systemctl --user --type=service --all`; Python `importlib.metadata.version()` in each named environment. GPU query fields `pci.link.gen.current`/`pci.link.width.current` were rejected by this `nvidia-smi`, and `nvidia-smi -q -d PCIE/P2P` failed to parse; both were replaced by `nvidia-smi -q` and `topo -p2p`. No model, CUDA tensor, stress test, or Docker job was started.
