# Offline search1 independent prelaunch review

Decision: **rejected**. No approval marker is issued.

Exact candidate package `777e41a87b9f80036fbb0403321166400f8f3039ecf41a235b14ee82f885e7c9` and manifest `66e9115097e6dc5044c25dcb4c93422469e9f9414509928bbc090fc4443e053c` remain frozen. Independently verified all 11 live pins, 10 copied archives and the remaining native binary full SHA/stat. All five focused CPU controls pass.

## P1: cleanup accepts a replacement container

The new entry rebinds `inspect_owned_name` but keeps `native_cli_fake_v11.reconcile_attempt`. At lines 350–355, it removes the currently inspected ID and replaces the saved receipt ID without comparing it with the original launch ID.

The independent CPU reproduction supplied original receipt ID `aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa` and a fully valid replacement inspect ID `bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb` with matching name, marker, image, UID, five mounts, network and caps. The actual new inspection callback passed; the actual inherited reconciliation selected `docker rm -f` for the replacement, overwrote the original ID, marked removal and recorded no unresolved ownership. Only external subprocess/removal boundaries were mocked; no Docker command ran.

A separate successor must reject ID turnover before removal and preserve the original receipt ID. Frozen1 must remain unlaunched.

Evidence: `OPENSCIENCEOFFLINESEARCH1_INDEPENDENT_CPU_REVIEW1/audit_result_v1.json`, SHA `09224f9b03237cd86d1d96eada96a9b70ae6851e5d2eb24e8889d9c5864ac185`. The JSON report binds the full source/review map and independent evidence hashes.

CPU checks cover synthetic preparation/provider/search-result guards. They do not establish actual offline native search. The image/revision gate recorded by the author was not independently rerun because it invokes Docker. No implementation, frozen candidate, GPU/model/HTTP/Docker/unit/lease operation was changed or started. No offline prerequisite or downstream native task approval follows from this rejection.
