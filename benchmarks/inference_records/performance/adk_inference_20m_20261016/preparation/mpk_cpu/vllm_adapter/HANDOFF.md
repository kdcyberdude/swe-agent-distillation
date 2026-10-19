# Executable external binding and single-request lifecycle bridge

`mpk_staging/vllm_adapter/bridge.py` is stdlib-only at import; no Torch/CUDA/model imports or allocation executed during development. It normalizes the actual E2B MP0 observer schema, inspects retained realtensor storage metadata when calledinsideanadmittedworker and binds realobjects using pinned `PersistentKernel.attach_input(tensor,name)`, returning realDTensors to the model lowerer. It does not invent a `PersistentKernel.decode` API.

## Implemented guards and lifecycle

- Actual `untyped_storage().data_ptr()/nbytes`, `storage_offset`, `data_ptr`, shape andelementstrides establishbytecapacity and pointerintervals. Writablecache/output aliases with anyboundinput are rejected evenif symbolicrootGUIDsdiffer. OriginalBF16 andint64position metadata, oneCUDAdevice, explicitphysicalUUID/nativeidentity, original35layertypes/GQA/sharedowner13/14 are enforced.
- TRITON_ATTN source metadata requires original `[blocks,1,block_size,2D]`, activeper-tokenphysicalpage list, validpositions andownercoverage0–14. Contiguouscopies must be BF16[32768,D]; slidingonlyhaslast512validrows, fullhasallprefix. NativeproducerCUDAevents are retained; `wait_ready(existingstream)` enqueuescopycompletionwaits beforeanycompiledstep. No stale nativeblocktable isreusedafterrequestrelease.
- Singlethread/B1 only. Suspendedepochresumesonlyidenticaltokenhistory. Prefixreuse reportsactualcachedtokenextent **andthependinguncachedlasttoken**, not anincorrectwholehistoryhit. Newtoolhistory, prefixextension andcompactionexplicitly requirefreshnativeprefill/export+epoch; unsupportedmulti-requeststatefailsclosed.
- Caller mustpassoriginalmax_new_tokensremainingcontextcapandoriginalgeneration-configEOSset `{1,106,50}`. No2-tokenEOSsubset isaccepted. InitialEOS/cap completeswithoutanextrastep. Cancelinvalidatesepoch andheldbridgebindings; itdoesnotclaiminterruptingarunningGPUkernel.
- `decode_step` invokesanexplicitactualcompiledstepcallbackwithtoken/absoluteposition/positiontensor/thewaitedstream andreturnslogits; sampler/functionalgradingremainoutside. E2BownerprovidesONEPASSwrapper. Nofakeinferencefunctionorgeneratedresponseisprovided. Storage isrecheckedbeforelaunch. MPKgraphbind/compile andactualruntime trace areseparaterequirements.

SevenCPUmetadata/lifecycletests pass usingactualcheckpointlayertypes andsynthetic**storage metadataonly**, neverfakegeneratedinference orCUDAobjects. Testscoverphysicaladdressalias, undersizedrootstorage, invalidalignment, crossdevice/missingcompletionevents, epoch/cancel/prefix behavior, EOS50 andcombined32Kcap, B1/windowvalidity. TheydonotproveactualGPUcopy/data correctness.

## Native inspected contracts

InstalledvLLM `v1/attention/backends/triton_attn.py:545–618` exposesquery/KVmetadata andcachelayout; reshape/cachewrite code760–795 usestranspose(1,2).split(D,-1). `model_executor/models/gemma4.py:414,541–574` definesoriginalscale1/sharedreaders/norms. PinnedMPK `persistent_kernel.py:746–780` retainsattachedactualtensorrefs. `models/gemma-4-E2B-it/generation_config.json` givesEOS1/106/50. E2Bownerimplementsactiveforwardhookexport beforeallocatorreclaimsblocktables.

## Still unverified / next step

NoGPUlaunch, nativecachecopynumericalcheck, fullquality, prefixextensionreuseorconcurrentrequestsupport isclaimed. Modelsymbolcoverage/originalweighthashes remainenforcedbyE2Bgraph/exporter; bindingcapacity doesnotprovefullmodelsemantics. TheactualgeneratedONEPASSschedulercurrentlyfailscompilationinupstreamruntime; primaryassignedseparateexactruntimeimplementation. Onlyafterthatclosescanacoordinatoradmitrealnativeprefill+MPKstepnumerical/tracecomparison. Thisbridgeisnotcompletepersistentdevice decoding orfullvLLMintegration.
