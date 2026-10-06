# Capacity2 root controls v1 independent supplement

**Rejected; no approval marker.** Existing Capacity2 main source review `ba6786d75b5adbc146865f9cfcdf10fddf6b5deed17b2302859393823886e3e5` remains unchanged.

| Severity | Location | Finding |
|---|---|---|
| P1 | `/tmp/root_capacity2_ready_v1.py:11` | Live-only controller ownership rejects actual terminal V5 before readiness. The body also assumes two live GPU child groups and six live workers. |
| P1 | `/tmp/root_capacity2_cleanup_v1.py:27` | Required V5 predecessor terminal file is absent after its strict empty-actor-ID rejection; actual cleanup fails on that file and, if only its hash receipt is fabricated for diagnosis, next rejects the unchanged empty ID list at line39. |

## Independent evidence

OriginalV5 PID653387/start5625056/Invocationde657cf674b94ca7a2f6e650bc4f8249 has no current process or cgroup. Its immutable log records the original actor-cleanup guard failure. Original8 receipt SHA `2dbd4900c490c302d2ba4d852d4d2c1ac458ae0913990d20eec7d11e12277499` has `owned_container_ids=[]`, remainingIDs empty, cleanup-state complete, no monitor faults, and saved verifierTrue/pytest0. Runner log records actual full actorID `e82bd5be229f8981e6d8d73ffd2fff17c186e17ca8c45a9ac12ca8c53c4fc5e6`; this review does not independently establish that actor's absence. Original receipt and failure are preserved.

Three CPU reproductions execute actual readiness ownership/cleanup functions with explicitly synthetic manager/readiness/terminal responses. They reproduce terminal-controller rejection, missing predecessor receipt, and unchanged empty-ID rejection before any GPU/Docker/create/lease action. All expected failures pass first attempt. One unrelated navigation rg filename error is preserved separately.

## Exact controls

- Launcher: `8528092e07d5899b1b39ab4b6597847d870ae7c11279e8da561b1c95cd6184cf`.
- Cleanup: `cc81fca57df14baf0b209c424803cdb1cd141e1e3d511b61f8d68b73e4ce7c6b`.
- Readiness: `dbadf9baeef480544c5c85dc2963ea68d27a24f5077f06fb8f64547ce694b6fc`.
- External plan: `be4a87579e0019d5f6ca40b250abb68bdaec4b5d38c318a2339de7d3e5ea7641`.
- Telemetry manifest: `717b8f08837f5981868436a61db43770e323d7396a8dedaaf9066ac9dc90a3cc`.

The actual root source/model checker passes unchanged main92 live/archive pins, review/manifest/package identity and existing full-checkpoint-hash receipt/current stat. Main16CPU/200GiB/zero-swap/3600+90 plus telemetry1CPU/1GiB/3690+90 totals17CPU/201GiB/noDocker. The worker waits for original ownership and checks actual unit/cgroup/effective caps/lease before CUDA. Root writes that owner before telemetry. The support lease command requests bounded resources; this launcher does not publish separate effective support-property proof.

A separate version must handle exact live **or terminal** predecessors, preserve original8's incomplete ID receipt, bind recovered original actor provenance and full-ID absence, and use the applicable current/recovery/queue identities. Root's later separate recovery and task9 launch do not repair frozen v1.

No actual root prepare/readiness/cleanup/launch action was performed. No GPU/model/HTTP/Docker/unit/lease mutation occurred. No collected-unit defaults are used as original exit proof. This rejected supplement grants no readiness/drain/launch permission; one exact32768 synthetic backward remains the only proposed scope, with no optimizer, policy or GRPO qualification.

Full bindings and immutable reviewer evidence are in JSON SHA `5304cba42058398fbe9bb907e11d233de1be1b7fdf29c0eea6dd203371aaf895`.
