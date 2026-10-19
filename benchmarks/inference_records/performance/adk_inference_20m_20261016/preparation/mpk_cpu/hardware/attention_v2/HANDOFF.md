# Attention plus owner127: host syntax closed

**CPU-ready real MPK registration**, not executed decoding. `combined_attention_owner127.patch` applies directly against pinned working MPK (`f9eb70c254acefc9f3667b2a973d0dcf25471fce` plus retained original localchanges). It includes sealedv1 attention wiring and new owner127; do not also applyv1 attention patch when usingcombined. `owner127.patch` is the incremental patch atopv1. Neither modifieslivecheckout.

The isolatedsnapshot `/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_attention_v2/source` contains actualpatched source files. The entire actual `src/kernel/task_register.cc` passes `g++ -fsyntax-only` with originalCUDA/CUTLASS/JSON dependencies, not stubs, in0.98seconds (`host_syntax_v2.json`). One earlier command stopped on omittedCUTLASSinclude before reaching registration; its independentfailure is preserved. Exactcommands/sourcepins/admission are retained. Core30compiler is closed; no CUDA runtime/device call, model load, GPU launch or lease occurred.

## API and ownership

- Task124 `gemma4_attention`: Q/outputBF16[8,D], cachesBF16[32768,D], int64position[1]; eight128threadCTAs, head-slicedQ/output, replicatedreadonlyKV/position. D256/window512 orD512/window0, originalscale1.0. This is explicitly contiguousofflineKV, **not nativepagedvLLMKV**.
- Task127 `gemma4_kv_store`: Pythonmethod `gemma4_kv_store_layer(key,value,position,keys,values,D)` acceptsBF16[1,D]currentK/V, int64[1]position andBF16[32768,D]cacheoutputs. One128threadCTA, outputsdeclaredtoMPKtaskgraph. OriginalBF16bits copiedwithoutconversion by the alreadycompiled `owner_store<D>` devicecallback.
- Owner task hostguards surviveNDEBUG and reject wrongdtype/stride/shape/grid/arity/alias. Source andK/Vcache storage must be disjoint; eachcache outputdisjointfromother. Attention outputdisjointinputguid check exists atPythonboundary. Viewssharingbaseguid requireadditionalcare: noGPUimport/adaptermayassume distinctPythonGUIDalone provesdisjointstorage.
- Currentposition mustbe0..32767; devicecallback hasassert. GPUcommandsmustpreserveassert-enabled89/120flags ascompiled, or implementalways-onvalidateddeviceposition beforeNDEBUGlaunch. Compaction ishandledbyexternalnative32Kpolicy, neverbyresettingpositioninsideimportedcache.
- ActualgraphmustpublishownerK/Vwritesbeforeattentionandsharedreaders; sharedlayers15..34mustomitownerstoreandreferenceowner13/14. TheseorderingconstraintsarenotprovenbyCPUregistration.

FiveCPUownerABIchecks pass: bothheadgeometries, wrongprecision/shape/stridepre-mutationrejection, cachealiasrejection, release-safehostchecks, exactdeviceheaderbyteidentitywithsealedv1. TheyusearecordingCPUgraphonlytoscreenthebuilderABI, **notasMPKruntimesimulation**. ActualdevicecallbackcompilationSM89/120 isreusedfromsealedv1; unchangeddeviceheaderhashprovesthisreuse. Nogeneratedoutputorqualitycorpusclaim.

## Next real scheduler chain

Coordinator integratescombinedattentionownerpatchwithE2Bnorm/RoPE122/123andelementwise125inaversionedsourcesnapshot. ThemodelagenthasreceivedbothAPIsandQ/outputviewrequirement. Buildactualextensionwithoriginalsource/dependencies, explicitISAandSM12099KiBpatch. Constructnative-inputnorm→RoPE→ownerstore→attentiondependenttasks, importrealnativeprefillKVwithvalidatedpositionsandlayout, thenadmitaboundednumerical+GPUtraceexperiment. ExistingunchangednativeBF16/FP64andfullqualitygatesremainbinding. NoGPUrequestisCPU-readyuntilrealextensionbuild,inputcapture/cacheimportanddeclarednumericalcontrolclose. Thishandoffdoesnotclaimaschedulertrace,completepersistentdecoding,vLLMintegrationorspeedup.
