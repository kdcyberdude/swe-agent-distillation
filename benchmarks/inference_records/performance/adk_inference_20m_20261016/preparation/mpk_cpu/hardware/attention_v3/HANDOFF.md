# Attention/owner v3: alias, position and task geometry guards

CPU-ready integrated-source correction; no GPU execution or numerical qualification. Apply `mpk_staging/hardware/gemma_attention_v3/combined_attention_owner_guards.patch` directly to original pinned Mirage working source. Alternatively apply `incremental_guards.patch` atop sealedattentionv2. Preserve all sealedv1/v2bytes. The final isolatedsnapshot is `/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_attention_v3/source_v2` (`snapshot_manifest_v2.json`).

## Closed checks

- ActualDTensor `resolve_base_guid()`, signedbyte `view_offset` and elementstrides determine bytefootprints, with alignment/positivedimensions/stride/overflow checks. DistinctviewGUIDs no longer hide overlappingstorage. Overlappingoutput/inputviews, K/Vviews andposition/data overlap are rejected. Adjacentdisjointsame-rootviews remain accepted. Owneroutputs cannot overlap eachotherorcurrentsourceinputs. Hostguards throwexceptionsand surviveNDEBUG.
- Bothattentionandowner hostregistration require exactblock/grid dimensions, forlooprange1, expectedforloopdimensions/maps, exactlyonevalidtasklocaltensor and alltaskglobal/localrankshapes. Attentionrequires eightdisjointheadtasks, owneronecachewritetask.
- Deviceposition0..32767 and128thread/blockgeometry checks use unconditionalPTX`trap` plusreturn, notassert. TheyremaincompiledwithNDEBUG. Originalhead256/window512 andhead512/full/scale1/GQA8:1/BF16 contracts remain unchanged.
- SixadversarialCPUtests exercise actualstagedPythonmethods: differentGUIDoverlap, adjacentviews, ownercacheoverlap, invalid/negative/misaligned/overflowedoffsets, positionalias andnoncontiguouscache rejection. Recordinggraphs validatehostABIonly, notruntime.
- Actualwhole`task_register.cc` passesg++syntaxwithnowarnings. BothSM89/SM120deviceTUs compilewithNDEBUG, nowarnings. `compile_results_v2.json` includesMMDdependenciesprovingactualv3headerwasused; itsSHA256 is `519dcd7f49d09cd9f7d7b31a261d711a7e0489395b526febc85f412ed8b9b6d8`. Core30/oneprocess/thread/4GiB/60s commandsclosed; noGPUcalls.

## Preserved harness evidence

Firstv3hostcompile passedwithasignedGuidType→size_tnarrowingwarning; finalsourceusesactual`type::GuidType`andpositiverootcheck. Firstv3NVCCcommandsincorrectlyleftTUinsealedv1directory, soquotedincludeusedv1headerbefore-Iv3; thosecompilesareexplicitly**invalidv3guard evidence**, preservedin`compile_v1_scope_failure.json`. CorrectedTUsareco-locatedwithv3headerandMMDconfirmsprovenance. Noearlierfailurewasdeletedorcreditedasapass.

## Scheduler/store ordering review

Actualpinned`src/kernel/annotated_graph.cc:138,315,416` keyswriters/readers by`resolve_base_guid()` andusesviewboundingboxes. Task127declares3inputs/2cacheoutputs; subsequentTask124declares4inputs/1output, includingthecacheGUIDs. Anownerstoremustbeemittedbeforeitsattention/sharedreaders; def-useanalysisthenaddsproducer→consumeredges. Wholecacheoutputs conservativelyserializeallheadreaders. Same-windowviewsretainfine-grainmapping; differentoverlappingwindowsproducecoarsebarrieredges (`annotated_graph.cc:393`). Runtimecode addsbyteviewoffsetstoactualIOpointers (`runtime.cc:1599,1669`). Thisisinspectedsourcereasoning, **notanexecutedscheduler/barriertrace**. Integratedgraphmustretaincorrectowner13/14referencesandsharedlayersmustneveremitstore.

## Remaining limits before GPU admission

MetadataaliaschecksassumecorrectDTensorrootmapping. Separatelyregisteredexternalbufferscanhave differentrootGUIDs yetbindoverlappingactualdeviceaddresses; nativeimport/executionadaptermustalso validateactualbindingbyteintervalsandrootallocationcapacity. ThisCPUagentcannotprove thoseGPUbindingsanddidnotprobe them. Existingviewconstructionchecks enforceparent bounds for validgraphviews; taskregistrationdoesnot independentlydiscoverunknownexternalallocationcapacity.

Anintegratedschedulerbuild, realnativeinput/KVimport, unchangednativeBF16/FP64numericalgates, workeroccupancyandactualGPUtrace remainrequired. Thetrapfailurepathhascompiledbutnotexecuted. Nostandalonespeedup,qualitypass,completepersistentmodeldecodingorvLLMintegrationclaimismade. CoordinatoraloneadmitsGPUexperimentsafterthesedependenciesclose.
