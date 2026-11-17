---
title: Gemma 4 competition controls and the E4B training-data contract
date: 2026-11-08
input_shape: concept
subject: Current competition rules, submission compiler, compaction and faithful agentic SFT
---

# Gemma 4 competition controls and the E4B training-data contract

**We can change the submitted agent, prompts, skills, supported generation settings and LoRA adapters. The current published submission interface exposes no direct override for the host's compaction threshold, compaction prompt, event selection or vLLM engine settings.** These settings are configurable when we own the Python host, including local evaluations. The freshly downloaded public starter and a hash-matched copy of the published guide use **14,336**, not our preferred 75%/24,576-token threshold. Treat 14,336 as the documented baseline; the exact currently deployed private scorer configuration is not independently observable.

This audit precedes the dataset rebuild. It changes no training code, dataset, running worker, checkpoint or UI. The next corpus should preserve published assistant reasoning, narrative, calls and observations in their causal order, then reproduce the supported host's context construction. A locally improved harness is useful research, but cannot silently become the competition training/inference contract.

## Evidence and freshness

On November 8, 2026, we retrieved the ten current competition content pages, the organizer's current Getting Started notebook, the wheelhouse file inventory, four relevant package wheels, and all **316 discussion threads** listed by the paginated API. The snapshot has 1,023 comment/reply records: **984 available bodies were reviewed**, including 123 recovered through a second endpoint; 39 bodies remain unavailable. Embedded images/screenshots were not visually inspected. The discussion coverage appendix records every thread, disposition and remaining text gap. Private discussions and subsequent edits are outside this dated snapshot.

Primary sources:

- [Competition rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules), including foundational rules.
- [Model, budget and harness rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/model-selection-budget-and-harness-rules), [evaluation](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/evaluation), [data](https://www.kaggle.com/competitions/gemma-4-developer-agent/data), and [timeline](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/timeline).
- [Organizer starter notebook](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent) and [official wheelhouse](https://www.kaggle.com/datasets/metric/gemma-4-developer-agent-wheelhouse).
- [Complete discussion review index](gemma-4-competition-discussions-2026-11-08.md).

The current notebook and all four inspected wheels are byte-for-byte identical to this repository's October 15 source lock. This is a fresh comparison, rather than an assumption that nothing changed:

| Artifact | Current version | SHA-256 |
| --- | --- | --- |
| Getting Started notebook | Current downloaded notebook | `8e7d84a326acae509fb596163ba085831961b588b86d51af31e037c5319b917c` |
| `adk_submission` | 0.2.13 | `f156f0bd84580ccb9334726d114d7a5481f16d3a6e2887cc4d276ced0ef8d99d` |
| `google_adk` | 1.36.1 | `1a2f6868c509e3151fb0de3575a7d18b45c338be86f420924dad74e7193631a0` |
| `swegemma` | 0.2.11 | `9ad876581f3acde8ec3c369858f0834e2b9f41a3cffce3ca42f09cb090aea9d3` |
| `adk_eval_core` | 0.1.0 | `e614e1b2fe8d886a634871e4c57f9887e1cc66e8c27300f8503a43c6e3ca82f3` |

Local evidence is retained under `/alex/gemma_swe_artifacts/competition_contract_audit_20261108/`: page JSON, topic bodies and paginated replies, source wheels, extracted source, review dossiers, coverage counts and hash receipts. The relevant public source line references below are relative to `source/`; `starter.txt` concatenates notebook source cells without outputs.

**Authority matters:** rules establish permission; compiler/runtime source establishes what the public implementation supports; organizer replies clarify dated behavior; participant reports identify hypotheses and regressions. An unanswered question establishes neither permission nor a fix. The exported discussion API omits organizer badges; Ryan Holbrook, Elan Markowitz and Ashley Oldacre are identified through their official announcement/welcome posts. Private deployed bytes were not available for inspection. The competition-file download of a fresh `HARNESS_README.md` required Kaggle authentication. The targeted recheck below recovered a public GitHub copy matching the official guide's previously recorded hash; this establishes that pinned guide's content, not the current authenticated download's bytes.

## Targeted recheck: configurable in Python versus exposed to a submission

The user's challenge prompted an additional source and forum check on November 8. **“These settings cannot be configured” would be too broad.** There are three different surfaces:

- **Our Python host/local notebook:** configurable. `VllmConfig` exposes memory utilization, context length, parsers, KV-cache type, speculative configuration and additional server arguments. ADK exposes `EventsCompactionConfig.token_threshold` and a custom `LlmEventSummarizer(prompt_template=...)`. The official [ADK v1.36.1 summarizer](https://github.com/google/adk-python/blob/v1.36.1/src/google/adk/apps/llm_event_summarizer.py) and [compaction config](https://github.com/google/adk-python/blob/v1.36.1/src/google/adk/apps/_configs.py) were downloaded from GitHub and match the corresponding competition-wheel source bytes exactly.
- **Submitted model-request settings:** configurable through supported `generate_content_config` fields, including temperature, top-p/top-k, output allowance, seed and thinking configuration. Calling all vLLM-related settings immutable would incorrectly include these supported request controls. Adapter choices also indirectly influence the host's inferred LoRA serving configuration.
- **Private scoring host/engine and native App compactor:** no direct participant override in the inspected public interface. Editing a Python `VllmConfig` or App construction cell changes our own evaluation, rather than automatically transferring those host settings into `submission.zip`. The published contract has the organizer inference script load the agent archive and selected budget settings.

Additional verification:

1. Refreshed the complete 316-topic index, eleven directly relevant technical threads and all competition content pages. There were no new/changed comment metadata or content in those checked threads, and no page-content changes since the first audit. The freshly pulled organizer notebook still has the recorded October 15 hash.
2. Ran a **CPU-only schema probe** against the exact downloaded compiler source: supported sampling accepted; ten placements of vLLM/compaction/prompt overrides rejected with extra-field validation errors. A callback name is schema-valid, but the inspected host still supplies no callback registry. This tests public schema behavior, not the private scorer.
3. Executed the exact isolated notebook budget-parsing assignments with added compaction/vLLM mappings: supported budgets changed; those added mappings were not consumed, and the App's literal threshold remained 14,336. No GPU, inference or Kaggle submission was used.
4. Retrieved [this GitHub guide copy](https://github.com/johnsonhk88/kaggle-Google-The-Gemma-4-Developer-Agent-Competition/blob/main/src/sample/HARNESS_README.md). Its SHA-256 is **`445000219b803942c469391ec8b69791a31e9cec2f934738c767e34b5ca0aa1f`**, exactly the published guide hash in our October 15 source lock. Sections 2.1–2.2 describe declarative submissions and four budget overrides; §§3.1/7.2 describe host serving and compaction, with threshold14,336/interval15/overlap2/retention5. Another community copy had different bytes and interval5, so mirrors are not interchangeable.
5. Rechecked the [October 7 organizer promise to consider making compaction configurable](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745805#3534268), [October 8 custom summary-prompt request](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747186), [October 22 kernel request](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751311), and [October 23 exact-scorer-settings question](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752017). The promise is not a delivered interface; no later enabling answer appeared in the refreshed evidence. On [September 27 the organizer explicitly said scoring packages cannot be modified](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743800#3529108).

**Confidence boundary:** the public schema, host code and pinned guide support the conclusion above. They do not justify a 100% claim about unpublished private deployments or future organizer updates. This is an interface limitation, not evidence of a blanket rules prohibition on improving local serving or designing memory within supported agent controls. The private inference script was not obtained, so an organizer-confirmed supported key/path would be required to establish an additional private override.

Recheck receipts, downloaded GitHub sources, exact schema cases and scripts: `/alex/gemma_swe_artifacts/competition_controls_recheck_20261108/` (`freshness-check.json`, `github-source-identity.json`, `cpu-control-probe.json`). Dataset, training, checkpoints and UI were not changed.

## What we can change

| Surface | Supported change | Boundary and implication |
| --- | --- | --- |
| Base model | Choose one supported QAT variant: E2B, E4B, 12B or 31B | Every agent/subagent in one submission must use that same variant. Qwen or another teacher cannot become a submitted actor. |
| LoRA | Attach PEFT `.safetensors` adapters through `adapter:`; use different adapters on different agents | `adapter_config.json` plus `adapter_model.safetensors`, under `adapters/<name>/`. Confirm routing and nonzero effect, rather than assuming presence means activation. |
| Agent instructions | Edit `instruction`, `description`, prompt files and sandboxed `!include` references | Can retain `{problem_description}` and optional `{hints?}` in each actor's persistent instruction. No `global_instruction` field in the inspected compiler. |
| Agent structure | `LlmAgent`, `SequentialAgent`, `ParallelAgent`, `LoopAgent`; subagents through `config_path`; `AgentTool` delegation | Structural acceptance does not prove every workflow behaves well under continuation/compaction. Parent/peer transfer flags are supported on LLM agents. |
| Tool exposure | Choose a subset of the nine predefined tools, add supported `agent_tool` entries and skills | Ordinary tool strings are host-registry lookups, not Python imports. A missing tool can still be requested by the model and fail. |
| Skills | Ship `SKILL.md`, resources and sandbox-executed scripts | Supported route for custom deterministic search, editing, test-output filtering and file-based notes. Scripts do not replace the host Python tool registry or App. |
| Sampling | `temperature`, `top_p`, `top_k`, `seed`, presence/frequency penalties, stop sequences, `response_mime_type` | Limited to compiler fields, organizer constraints and backend support. No arbitrary vLLM kwargs or `response_schema`. |
| Generation allowance | Set `max_output_tokens`; set thinking budget, `thinking_level` and thought-history behavior | Static configuration per LLM agent; backend support still applies. No exposed per-request callback to calculate and clamp the remaining context dynamically. |
| Declarative state | `output_key`, state interpolation, `include_contents: default/none` | Useful for bounded handoffs. `none` keeps current-turn context instead of full conversation history; an explicit sufficient handoff is necessary. It does not itself implement rolling compaction. |
| Workflow limits | `LoopAgent.max_iterations`, tool/turn/time controls described below | All remain inside the host's global budget. `skip_summarization` on AgentTool is not a switch disabling App compaction. |
| Offline adaptation | SFT, LoRA training, data mixtures, external teachers subject to licenses and rules | We can preserve and supervise published reasoning. The final artifact must use a supported inference path. |

These controls are grounded in `adk_submission/schema.py:155–227,235–406`, its builders/resolvers, and the current model/harness page. The September 26 and October 16 [custom-tools organizer answers](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743573#3528747) specifically direct custom Python tools into sandbox skill scripts.

The exact allowed base identifiers are:

```text
gemma-4-e2b-it-qat-w4a16-ct
gemma-4-e4b-it-qat-w4a16-ct
gemma-4-12b-it-qat-w4a16-ct
gemma-4-31b-it-qat-w4a16-ct
```

The October 11 [organizer announcement](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748287) supersedes early 31B-only answers. It suggests concurrent ParallelAgent LLM calls, with sequential tool execution, but also acknowledges an ADK 1.x parallel/tool issue. ParallelAgent is a supported declaration with a runtime qualification requirement, rather than a proven speed improvement or a categorical prohibition.

### Tool and skill boundary

The predefined tool names are `run_command`, `submit_patch`, `get_status`, `read_file`, `edit_file`, `write_file`, `get_code_neighbors`, `search_similar_code` and `get_code_subgraph`. SkillToolset supplies skill-loading/resource/script operations when skills are declared. Train against their actual compiled declarations, including argument names and result encoding.

We can package a reliable single-string shell editor, bounded repository search or concise test reporter as a skill. We cannot submit a patched host `edit_file` implementation or tool parser. A script can control what its own command emits before a host output cap; it cannot recover output already discarded by the host. Skill scripts also cannot assume host graph/embedding files are mounted inside the task sandbox; [that access request remains unanswered](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751560).

**There is still room to design better memory within those controls.** For example, a declarative agent can write a bounded plan/handoff to `output_key`, another can consume that state through its instruction, and skills can maintain task-local factual notes. A consumer using `include_contents: none` receives current-turn context rather than the full history. These are candidate memory architectures to validate against the actual Runner; they do not replace its compaction config, guarantee pruning within one long tool loop, or establish a custom automatic token trigger. (`google_adk/google/adk/flows/llm_flows/contents.py:70–93`.)

Current public-host packaging caps are 3 GiB unpacked, 10,000 files, 1,000 YAML files, 50 MiB YAML/skill limits, 500 agents, depth 50, 500 loop iterations, 1,000 skill declarations, and instruction budgets of one million characters per agent/ten million cumulatively. The YAML limit also constrains cumulative YAML/include bytes and expanded content. The public starter passes these limits explicitly; private-host overrides are not independently measured. Validate the final archive against the current organizer compiler. (`swegemma/config.py:34–57`; `adk_submission/yaml_loader.py:182–189,301–313`; older wheel metadata has inconsistent smaller examples.)

The host's actual archive extension allowlist is **`.yaml`, `.yml`, `.md`, `.txt`, `.py`, `.json`, `.safetensors`**. This overrides the compiler library's broader defaults. Ship custom skill scripts as supported Python files; a packaged `.sh` or `.pyc` is not accepted by this path. Bash commands remain available through `run_command`. This is another place where generic ADK/skill examples cannot substitute for the competition host configuration. (`swegemma/config.py:19–31`; [organizer `.pyc` rejection explanation](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749200#3538603).)

### Evaluation settings: what is actually read

The public starter reads the `evaluation` mapping in `eval_config.yaml`/`.yml`, or the root mapping if absent:

| Key | Public starter default | Meaning |
| --- | --- | --- |
| `timeout_seconds` | 300 | Individual sandbox command timeout; clipped by remaining task time. |
| `max_tool_calls` | 100 | Task tool allowance. Some status/submission operations are not counted identically to work tools. |
| `max_time_minutes` | 60 | Task actor time allowance. Setting 180 is parsed by the public path; it does not expand the global 12 hours. |
| `max_turns` | Unset; host runner falls back to 500 | Task LLM-call allowance. Public starter accepts `max_llm_calls` as fallback alias. |
| `verification_timeout_seconds` | 300 | Public local-evaluation option; do not assume it changes hidden scoring. |

`starter.txt:302–353`; `swegemma/config.py:125–200`; `swegemma/harness/agent_runner.py:713–721,788–810`.

The organizer's September 24 [four-key answer](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743063#3527819) confirms the first four controls. On October 12 he [clarified](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748428#3537362) that `eval_config` applies to the actor phase, while [hidden verification has an independent fixed 300-second timeout](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748428#3537307). Treat the alias and verification override as public-code affordances, not additional confirmed private controls. Historical “default no limit” wording conflicts with current starter defaults; use explicit intended values and retain the discrepancy in reproduction records.

The global allowance covers approximately 120 public-plus-private hidden tasks in one 12-hour run. Sandbox setup and model startup consume the allowance; patch verification is excluded. The rough ceiling is **six minutes per task before startup/setup overhead**, not 180 minutes for every task. A longer per-task cap can be useful locally but is not a competition throughput plan. No confirmed implementation change guarantees unfinished tasks score zero when the entire run overruns. [October 7 clarification](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745805#3534268), [October 15 follow-up](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749597#3539198).

## What we cannot directly configure in a submission

| Host-owned surface | Current public behavior | What this rules out for our training contract |
| --- | --- | --- |
| Shared context window | vLLM `max_model_len=32768` | No independent 32K input plus 32K output allowance. |
| Automatic compaction | Host App owns config and trigger | Adding `token_threshold: 24576` to submission YAML does not change it. |
| Compaction parameters | Threshold 14,336; interval 15; overlap 2; retention 5 | A 75% local trigger must be labeled a local variant, not the supported submission baseline. |
| Compaction prompt/input formatter | Generic ADK summarizer; text parts only | Cannot submit a replacement formatter that directly serializes all old calls/results. |
| Compaction model selection | Lazily initialized from a supplied LLM agent's canonical model, then cached | No independent `summary_model`/`summary_adapter` submission setting. Interval initialization with a workflow root can fail. |
| Summary generation request | New request; actor instructions/tools/per-agent generation config are not copied | Setting actor temperature or output cap does not establish matching summary sampling/cap. |
| Serving | Host vLLM launch, parsers, batching, cache, quantization and GPU allocation | Cannot deploy our faster kernels, another backend or arbitrary server flags through agent YAML. |
| Tokenizer/chat template | Host model files and Gemma reasoning/tool serialization | No supported submission chat-template override; altered training templates must still render the exact inference token sequence. |
| Host code/packages | Fixed organizer stack, ADK 1.x | Cannot upgrade scoring to ADK 2 or upload replacement host/compiler/verification code. |
| Lifecycle callbacks | YAML accepts names, but current host supplies no callback registry | Custom Python callbacks cannot implement dynamic context budgeting, automatic hooks or compaction overrides. Names are ignored in this host path. |
| Native tool limits | Command/read/graph/output policies belong to host | Cannot raise host output caps through unconsumed `eval_config` fields. |
| Task scheduling and verification | Host runs tasks and applies secret validation | No submitted scheduler, task-order control, grading changes or access to hidden fixes/tests. |

Source: `starter.txt:245–261,323–353`; `swegemma/harness/agent_runner.py:687–698`; `google_adk/google/adk/apps/compaction.py`; `google_adk/google/adk/apps/llm_event_summarizer.py`; `adk_submission/resolvers/callbacks.py:83–95`. The organizer [explicitly says scoring packages cannot be modified and ADK 2 is unsupported](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743800#3529108). More general ADK documentation describes capabilities that the restricted competition compiler does not necessarily expose.

“Cannot configure” means no supported control in the inspected path. It does not mean that every alternative adaptation method is formally forbidden. For example, full fine-tuned/merged checkpoints and arbitrary PEFT formats are **unsupported by the confirmed scoring path**: the organizer distinguishes that limitation from a rules-level ban. [LoRA-only scoring answer](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743383#3528749). The October 31 [request for other adaptation formats](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754594) remains unanswered. A generic weight-file extension accepted by discovery is insufficient evidence of executable support.

## Compaction: the behavior our examples need to reproduce

1. **The host triggers it automatically.** A pre-model-call processor can compact within a long invocation. The model does not need to emit a `compact` tool call. A post-invocation hook provides another opportunity.
2. **The token trigger is based on previous usage.** It reads the last reported prompt token count. Without usage it estimates text characters divided by four. It does not tokenize the imminent fully assembled request or reliably count new structured payloads. A large new result can overflow before that measurement catches up.
3. **Selection preserves a recent tail.** Token compaction starts with five raw recent events and can keep more to avoid separating calls and responses or compacting pending calls. Five events is not five complete user/assistant/tool turns.
4. **Older history is fed to a separate summary request.** The default formatter includes `part.text`, including retained reasoning marked `thought=True`. It omits structured `function_call` arguments and `function_response` payloads unless their information also appears in text.
5. **The summary replaces covered history in future model inputs.** The original session log remains append-only. On recompaction, the previous summary and newly selected older events can be summarized together.
6. **Sandbox files and ordinary session state persist through compaction.** They are not compressed into the summary. The next actor request still needs its instructions, original issue, summary and retained recent events, plus applicable state/tool declarations.

Source: ADK `flows/llm_flows/compaction.py:32–55`, `apps/compaction.py:129–173,239–455,584–694`, `apps/llm_event_summarizer.py:49–137`, `flows/llm_flows/contents.py:373–478`.

The interval setting counts **distinct runner invocations**, not every 15 tool calls or every 15 model calls. The normal tool loop can contain many calls inside one invocation; continuation nudges can create further invocations. Training data must reproduce this distinction rather than inserting a summary after a fixed number of actions.

Pre-request compaction supplies the current LLM agent for summary-model initialization. For a single E4B solver with an adapter, that can be the adapted E4B itself. The interval fallback instead supplies the App root: if the summarizer has not been initialized and that root is a workflow rather than an LLM agent, source raises `ValueError`. With multiple agents/adapters, initialization and reuse matter; do not assume it switches to each subsequent agent's adapter or to a designated summarizer. The summary request inherits model-level configuration but does not copy the actor's complete generation config.

### Why reasoning preservation matters here

Our prior source audit found **35,333 nonempty separate reasoning fields** in the admitted training traces that normalization omitted. Ordinary tool observations were retained, but retained observations alone are insufficient for this host: the compactor cannot directly read their structured payloads. Removing the assistant's recorded interpretation also removes text the summarizer could otherwise use.

Consequently, preserve released reasoning before the corresponding action, ordinary assistant text, call arguments/IDs and tool observations. Train the assistant to interpret results and preserve concise factual progress where supported. File-based notes and declarative state are additional legal memory channels, but their contents and use must be demonstrated causally; do not teach an imaginary host memory tool.

The source audit is retained at `/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106/trace-source-audit-20261108-v1/`. Its counts describe the audited admitted corpus, not all available Hugging Face data. Missing private reasoning from a publisher cannot be recovered by a different decoder; regenerated reasoning must be labeled generated, not original.

### Context and output allowance

The inspected defaults are actor `max_output_tokens=16384` and `thinking_budget=4096`, with allowed maxima of 32,768. There is no mandatory 8K output reservation. The 14,336 trigger plus the 16,384 default output allowance leaves a nominal 2,048-token margin, but stale usage, instructions, new outputs and template overhead make that arithmetic an unsafe fit guarantee. (`swegemma/config.py:59–67`; generation resolver and LiteLLM forwarding.)

Our preferred dynamic remaining-context budget would require a host request hook that the submission interface does not expose. We can choose a conservative output allowance per agent and keep tool results concise; we cannot claim to have installed an automatic exact remaining-token clamp on the private scorer. Any local dynamic-budget or 24,576-trigger implementation must be evaluated separately from competition parity.

`include_thoughts: false` with a positive thinking budget can still generate reasoning while stripping it from response/history. To disable thinking, set `thinking_budget: 0` explicitly. For reasoning-inclusive training and history, set and test retained-thought behavior explicitly. [October 10 organizer clarification](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747914#3536450); `adk_submission/resolvers/generation.py:119–143,270–278,315–331,403–429`. Reasoning transport also differs at cross-agent boundaries; a single-agent history test does not prove identical behavior in every workflow.

### What remains uncertain

| Question | Evidence | Working decision |
| --- | --- | --- |
| Exact private compaction threshold/backend today | Public notebook uses 14,336/subprocess; hash-matched published guide agrees14,336 but describes Docker. An older local guide quotes32,768. Later exact-value questions remain unanswered. | Pin the current documented baseline and disclose the private deployment gap; do not label24,576 competition compatible. |
| Can we supply a custom summary prompt or tool-aware formatter? | No compiler/App field; [specific request](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747186) has no answer. | No direct override in the supported submission path. |
| Can actor generation settings control summaries? | Source builds a separate request; [October 28 report](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753225) has no organizer fix. | Capture actual summary requests; do not copy actor settings by assumption. |
| Does ParallelAgent reliably work with tool-heavy subagents? | Supported schema/announcement, acknowledged ADK 1.x issue. | Validate the exact workflow; use as a candidate rather than a guaranteed optimization. |
| Can state or files survive between tasks? | Fresh task sessions and cleanup in public source; [policy request](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745975) unanswered. | Rely only on within-task persistence. |
| Are custom inference kernels or manual nonstandard adapter constructions accepted? | [Kernel request](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751311) and [manual-adapter question](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756792) unanswered. | No host-kernel replacement; standard LoRA remains the established route. |

The November 1 [tool-payload compaction report](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754783) and November 7 reply are corroborated by current source. Their broader claims about every task failing are not established. Recent malformed-edit, parser-hang, workflow and LoRA-effect reports are useful regression cases, not proof that all such submissions fail or that organizers deployed fixes. In an October 15 [LoRA reply](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749528#3539167), Ryan says the scorer uses the same patched vLLM 0.19.1 wheelhouse and adapters are active. That dated statement is useful evidence; it does not replace checking our own E4B adapter's effect on the exact serving stack. Stock upstream vLLM with the same version string is not necessarily equivalent to the organizer's patched wheel.

## Sandbox and evaluation assumptions

The public notebook uses a subprocess sandbox, despite the model/harness page describing Docker. Docker's default 4 GiB/2 CPU/network-none settings therefore cannot be assigned to the public notebook's subprocess backend. Exact private backend/resources are not established by this audit.

Within a public task, `/workspace`, task temporary files and its environment persist across tool calls and compactions. Each shell/Python call is a fresh process; exported variables, current shell directories and interpreter globals do not persist automatically. The subprocess helper kills child process groups on return, so background-daemon persistence is not a supported memory design. A new task gets a new in-memory ADK session; task teardown removes the sandbox. (`swegemma/sandbox/subprocess.py:311–516`; `adk_eval_core/sandbox/subprocess_sandbox.py:57–145`.)

Typical public tool caps include first 5,000 characters per command stdout/stderr string and file reads limited to 150 lines/10,000 characters. Graph/diff outputs have related limits. These cap what the actor ever observes. Our data converter must preserve the actual returned result, not substitute unobserved full logs. A single large result, especially via another execution path, can still exceed context limits. (`swegemma/tools/execution.py:20–73`; `tools/workspace.py:138–172,276–288`; `tools/graph.py`.)

L4 competition notebooks must have Internet disabled. Scoring cannot depend on hosted inference, downloading new packages/models or opening issue links. Offline skill resources and provided dependencies must suffice. Fixes to our local development environment do not change the hidden scorer.

Public-task grading needs separate calibration: check that the reference patch passes and an empty patch fails, without exposing reference/verifier information to the acting model. Many discussions report missing dependencies or source-import mistakes. The organizer confirms hidden tasks use different repositories and validate with reference fixes, so matching the four public repository names is not equivalent to matching the hidden distribution. [Organizer confirmation](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747248#3535945). Preserve strict official results and separately labeled environment-repaired development results.

There is a concrete distribution update: on October 5, Elan says **none of the private-repository tasks touch `async def` functions**, and such functions are at most 1.8% of functions in those repositories. He says private code graphs will therefore not be regenerated for the missing-async-node issue. [Official graph announcement](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745998). We should keep general Python repair/localization/editing/verification coverage and avoid treating public FastAPI async frequency as the hidden target mixture. Exact hidden issue-versus-PR statement proportions and graph-embedding generation details remain unanswered.

## Data, teachers and training eligibility

| Item | Current conclusion | Source/qualification |
| --- | --- | --- |
| Public 129 development tasks and supplied reference fixes | Competition permits local training/analysis; supplied test patches support local verification | Current Data page. This does not permit reading hidden tests or supplying reference fixes to an acting benchmark model. |
| External public SWE trajectories | Allowed subject to accessibility, licensing and other rules | Specific rules §2.6; [October 5 organizer approval of other open teachers and published trajectories](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746046#3533331). |
| Other open models as offline teachers | Permitted on the above conditions | They need not be the submitted Gemma variant. Final inference remains restricted. |
| Proprietary teachers | Conditional competition permission, subject to provider terms and required release licensing | [September 29 organizer answer](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/742807#3530102). It does not certify a specific GPT/Claude/provider agreement. |
| Competition data sent to hosted third parties | Unresolved interaction with data-security/redistribution requirements | Rules §2.4(b); [October question](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746251) and [November follow-up](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755542) have no organizer answer. |
| Training method | We can choose our offline optimization/data procedure and submit a supported LoRA | No rule requires three epochs, rank 32, Unsloth, a particular LR or omission of reasoning. These are our experimental choices. |
| Winning artifacts | Reproducible methodology/code/environment and required open-source licensing | Rules §§2.5/2.8; verify each upstream dataset/model/repository license separately. |

**Our project is deliberately stricter:** `benchmarks/sft_data/README.md` excludes all canonical 129 tasks and their entire repositories from this external SFT experiment, and forbids using their results to select checkpoints/data mixtures. This is our holdout policy, not a Kaggle prohibition. It also currently says teacher reasoning is omitted; that is a local preparation policy to revise in the authorized rebuild, not a competition requirement. This audit does not silently change either policy.

Preserve all relevant released trace information, subject to those boundaries. “Everything” cannot mean leaking reference/model-patch metadata into actor inputs, including future observations, inventing unpublished thoughts, retaining credentials, or copying incompatible source-harness instructions as if they were current tools. Keep immutable raw records and an explicit field-level transformation manifest so exclusions, remappings and quarantine decisions are inspectable.

Current participation limits are one submission per day, up to two final selections and five team members. Entry/team merger deadline: November 25; final submission: December 2; dates at 23:59 UTC. Optional paper deadline: November 12. E2B/E4B entries can qualify for the small-model bonus when selected among the team's final two submissions. [Official bonus announcement](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751104).

## Contract for the next dataset and UI pass

These are proposed acceptance conditions for the next implementation, not completed changes:

1. **Pin the deployed target before rebuilding.** Use the fresh public notebook/wheels, exact E4B tokenizer/template, compiled instructions/tools and explicit generation settings. Store local variants separately. Recheck public source hashes before the final evaluation; private parity remains qualified until confirmed.
2. **Preserve raw source information.** Retain all available released reasoning, ordinary assistant text, call IDs/names/arguments, results, errors and ordering. Record absent fields as absent. Strip source harness instructions only through documented protocol conversion. Preserve final narration unless a justified terminal-protocol mapping changes it; record that change.
3. **Render actual Gemma reasoning and action channels.** Do not supervise an empty thought closure in place of a source reasoning field. Do not move pre-action reasoning after its tool call. Use the exact chat template and verify token-level inference/training equivalence with representative text-plus-call, call-only, error and terminal events.
4. **Keep tool results as conditioning, with loss masked.** Supervise assistant-generated reasoning, text and tool-call syntax/arguments. Never train the student to fabricate tool outputs. Summary outputs are assistant targets too; their request/context must match the host's actual summary path.
5. **Replay native compaction over faithful events.** Recreate the automatic trigger, invocation IDs, recent event tail, previous summary and retained thought behavior. Use the same E4B family and qualification path for summaries. Do not replace the native text-only summary input with extra raw tool payloads at training time while leaving inference unchanged.
6. **Keep the original problem available after compaction.** Put `{problem_description}` and optional hints in persistent actor instructions, then verify each rendered continuation. Preserve the recent tool tail and latest summary exactly as the supported Runner does. File/state memory requires explicit demonstrable legal access, rather than assumed persistence.
7. **Fit every individual model request.** Count the rendered input plus supervised output, including thought/tool/template tokens, within 32,768, and check the configured completion/thinking allowances too. Preserve complete messages/call-result pairs. Quarantine genuinely impossible events with a reason; do not silently chop output, thought blocks or observations. A long trajectory becomes causally linked windows, not one enormous example and not unrelated randomly cut fragments.
8. **Make sampling visible.** The previous corpus supervised only a subset of recorded actions. Inventory every source decision, emitted target and omission. Prefer covering each eligible assistant decision once; if we deliberately sample for cost, report coverage rather than claiming the whole trace was supervised.
9. **Capture summary calls as well as actor calls.** The native compactor directly invokes the model and appends session actions; ordinary event-display traces can miss these paths. Retain request/response logs and session snapshots sufficient to reconstruct exactly what the next call saw.
10. **Extend the existing UI before launching full training.** Show raw → normalized → rendered/decoded stages, reasoning versus ordinary text, tools/results, loss colors, tokens by role/channel, and the full trace-to-window timeline. At compaction show selected source events, exact summary request/output, retained tail and next actor input. Flag every removed/reordered field and every unsupervised action. Keep sorting by total tokens.
11. **Validate behavior before paying for three epochs.** Run CPU format/mask/causality/holdout checks; then bounded serving qualification, multi-compaction continuations, tool recovery and external held-out task evaluation. Compare actual task success against the base model, not only teacher-forced validation loss. Reuse the user's rank-32/three-epoch training intent after the corrected contract passes; preserve old runs/checkpoints as evidence.

The strongest immediate correction is to restore published reasoning and preserve inference-compatible sequencing. The strongest memory improvement available inside the confirmed rules is to teach useful factual interpretation/handoffs and use supported prompts, skills and within-task notes/state. Raising a private compaction threshold or replacing its formatter is not currently an exposed submission option. None of these findings guarantees 50% task accuracy; that must be established by controlled task evaluation.
