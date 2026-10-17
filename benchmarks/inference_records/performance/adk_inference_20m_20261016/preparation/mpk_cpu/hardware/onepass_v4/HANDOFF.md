# MODE_ONEPASS runtime implementation: CPU build closed

`mpk_staging/hardware/onepass_v4/onepass_runtime.patch` implements missing runtime semantics against actual stagev2 source. It keeps MODE_ONEPASS; it does not substituteoffline/online modes or enable token/page/request scheduling.

## Exact behavior

`prepare_kernel` already seeds END as a start marker. The explicitONEPASS scheduler branch launches BEGIN only atiteration0. The single BEGIN broadcast increments allparticipating scheduler iterationsto1; the real END, triggeredonlyafterallleaf taskscomplete, emits scheduler/worker termination. AnunexpectedsecondBEGIN oriteration>1 traps. It never calls `prepare_next_batch` inONEPASS andneverchangescaller token/position/KV/request/page metadata. MetaABI slot5 remainsreservedbutisignored; no nonexistent`RuntimeConfig.prompt_length`fieldorservingassumptionisadded.

ONEPASS splitworker/scheduler launches now create, record, waiton anddestroy completionevents justlike theexistingoffline streamfences. Thecaller-providedstream waitsbothworkerandschedulercompletion; anexternalhostloop canthen safely synchronize thatstream beforeusinglogits orlaunchingthenextstep. This is necessary because upstreamONEPASS otherwise returnedwithunfenced privateworkerstreams. Thisdoesnotturnhostsampling/tokenloop into devicepersistentgeneration.

## Evidence

FourCPUtests pass, coveringactualsourcebranches,ignoredpromptmetadata, eventcreate/record/wait/destroy andtheactual220task/6event descriptorgraph's structuraldependencyclosure (24leafENDtriggers). This is structural CPUevidence, not GPUbarrierexecution.

Theactualgeneratedscheduler/launcher nowcompilesandlinksto sharedlibrariesforSM89 andSM120 usingthe originalchain source, MODE_ONEPASS, originalprofiling andactualupstreamcompilerflags. Times24.48s/24.11s; core30/oneprocess/thread/4GiB/60s each. Noload, init, runtimecallorGPUlaunch occurred. MMDdependencies prove overlayruntimeheader SHA`941b790d6b4e32277fc9215acd03011a55aa82b4cb7509c6166ccdaae8aab605` andexactstagev2callbacks werecompiled. Source/commands/outputhashes andfullcompilerlogs are in`compile_admission_v1.json`, `compile_results_v1.json`, and`dependency_sources_v1.json`. Originalfailedcompile remainsretainedseparatelybyprimary.

PTXAS: workerstaticshared2240bytes, workerregisters110(SM89)/102(SM120), combinedpersistentregisters96/104, nospills. TheseareMLPchainresources, notwholeE2Bresources. Existingwarnings remainexplicit: unused`_trace_t`, and function-scope`__shared__ TaskDesc` dynamicinitializationunsupported. Theworker copiesactualdescriptorsbeforeuse; thissourceobservationdoesnotreplaceGPUtracequalification. No warningwas hidden.

## Next admission requirements

Primaryintegratespatchintoanewimmutableversionedsnapshot alongsideviewfix/E2B/attention/QATtasks; noliveworker sourcewasmodified. Fullmodelcompilationmustinspectactualstaticshared plusdynamicrequestedmemory: instantiatingbothD256/512attentioncallbacks mayincreaseitbeyondthisMLPchain's2240B andoriginal3KiBreservation. Checkactualkernelattributes/occupancy atadmission beforeanypersistentlaunch. Keepworker/schedulerresourceheadroom andboundedtimeout.

ArealGPUtracemustshowonegraphperlaunch, alltaskcompletion, correcttermination andtwo successiveinvocationswithchangedinputswithoutreusingstalecounters. NativeBF16/FP64arithmeticandfunctionalqualitygatesremainunchanged. CorrectcompilationdoesnotproveGPUprogress, logits, generation, speedup orcompletepersistentdecoding. NoGPUexperimentisautomaticallyadmittedbythishandoff.
