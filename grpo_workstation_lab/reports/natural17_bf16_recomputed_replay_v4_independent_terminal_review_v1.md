# Independent actual replay4 terminal review

**FAILED — controlled numerical failure; original terminal cleanup verified.** No policy-parity/training approval marker. Prelaunch approval preserved unchanged.

Original mainPID527649/start4786627/Invocation`d77e6a5749cb400badc4197f1572fbce`; actual manifest `ce9043eef283b7c9c0bdab68aa8a05c12b5cba72fcba29e5ecd48197e54ebbbc`; control `222a67e847f732174a7e2a10bfff6f5a4f411c79586dc2a3c4b2dbae95eb46af`; package `6f641e89474949ab3b7525607490f23269dc8d095d4c75b5381dd03e5df50cc3`. JSON `324e35ed2b3edb6288606fffe8a787529918de2a477bbdf378fba271d71d1121` binds93 source/archive pins, runtime86/learner72, all actual raw/parent artifacts and independent evidence. Only permitted working manifest admission fields and external-plan manifestSHA changed. Old replay3/source79/learner65 and72 failed raw/terminal artifacts are unchanged.

## Fixed numerical gates

Mean<=0.02/max<=0.10 nats; all183 natural actions and independent1/2/92 prefixes verified on six ranks. Four actual score vectors are identical within each hardware group. Full means pass; all six full and midpoint maximum gates fail.

| Hardware / physical GPUs | Replay3 mean / max | Replay4 mean / max | Replay4 actions above0.10 |
|---|---:|---:|---:|
| RTX5090 /0,1,5 |0.01173782 /0.19300413 |0.00991976 /0.25160015 |7 |
| RTX4090 /2,3,4 |0.01206114 /0.32337761 |0.01038121 /0.23114395 |8 |

5090 largest outlier: zero-based action88/token8347/position1390, actor-1.68136060 versus learner-1.42976046.4090: action49/token179306/position1351, actor-4.17643499 versus learner-4.40757895. First/sliding actor and suffix checks pass.92-action actor maxima0.17792618/0.23668242 and suffix maxima0.12290668/0.22920179 fail on5090/4090. Last full-slice check is a self comparison, not an extra forward.

Softcap change lowers means on both hardware groups, worsens5090 maximum and improves4090 maximum while both fail.222 real BF16/nonmeta/CUDA head chunks cover1668 scored rows, four calls/six ranks/vocab262144 and exact head-dtype-softcap-before-float32 marker. Learner head dtype is established; actor hidden/logit/head tensors were not captured. Final scores/source alignment do not identify the remaining cause.

## Actual dispatch and terminal

Model values loaded with BF16 base/rank32alpha64 zero adapters, factory2/attention2/reductionTrue;2880 efficient forward/zero backward operators and no math/flash/cuDNN fallback. Legacy rank math_sdpa label is stale; typed factory/registry/chunked traces prove efficient2. No optimizer/backward/update; largest sequence1485 gives no32k qualification.

Original main_exit and same-boot unit-manager journal prove exit1. Checked main-start→exit547.112506s; unit-start→exit550.412771s, both within900. Journals4/2/2 bind original main/monitor/telemetry invocations. Main peak16.140423GiB, supports0.419624/0.025135GiB, swap peaks0; main16CPU160GiB and support2CPU2GiB bounds preserved. GPU allocated peaks14.684–14.709GiB/reserved17.135–18.774GiB within installed gates. Original main/torchrun/six worker/support PIDs and cgroups absent/empty; lease ended. Collected support defaults are not original exit proof.

Root cleanup20:22:24UTC proves selected GPUs, ports29686/8023/8036 and running Docker clear: `31040f2f3ea7cbe80d8fa5027d9f149dd05b7e14cdaeee117623990d5205764a`. Original resources are eligible for subsequent fresh admission; no current-free claim. SuccessorFP8#6 reused8036/4090s and later collected; newer service91/native20/FP8#7 have distinct owners. Predecessor cleanup v1 transient original90-worker exit failure preserved; completed script_v2 output is parent_predecessor_cleanup_v1.json `4552eb3670de1eb1f23cf6e6beb781a092c549c7aba953f89e78cbc61190ba92`.

## Utilization samples

109 samples,108 original-main-active. About452.22s from checked main_start to first profiled forward spans load/setup; no precise model-load-only boundary. Pre-scoring sample mean7.64% across six GPUs. Four forward profiles span87s including gaps;17 samples average87.02%, with14 simultaneous all-six100% samples. Whole-active sample mean20.06%. Arithmetic discrete means provide no time-weighted or sustained claim. Scoring-terminal v2 `5d536dc09bcefd3d866219b5c05b4af728e83e3f9ea326d5dd0679f94c63789e` binds actual samples/original workers/cleanup.

Read-only actual monitor reexecution passed original source/journal/identity/empty-cgroup audit and exactly reproduced saved failing parity/source72 receipt with publication intercepted in memory. Reviewer wrong-monitor/changing-successor-port/package-alias failures remain preserved; corrected checks pass. No old artifact, threshold or source changed. No BF16 policy parity,32k backward, optimizer/training, K6, task-quality or causal qualification follows.
