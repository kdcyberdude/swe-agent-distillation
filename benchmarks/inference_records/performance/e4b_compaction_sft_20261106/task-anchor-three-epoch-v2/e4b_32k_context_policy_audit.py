import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

state = Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
root = Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
measurement = state/'compaction-token-audit-v11-20261107.json'
native = state/'native-compaction-policy-inspection-20261107.txt'
growth_path = state/'event-growth-audit-20261106.json'
measured = json.loads(measurement.read_text())
growth = json.loads(growth_path.read_text())
C, normal, emergency = 32768, 24576, 28672
thinking, summary_text, margin = 4096, 2048, 512
summary_output = thinking+summary_text
summary_input_cap = C-summary_output-margin
assert summary_input_cap == 26112
assert normal+summary_output+margin <= C
assert emergency+summary_output+margin > C

report = dict(
    created_utc=datetime.now(timezone.utc).isoformat(),
    status='proposal_with_checked_arithmetic_and_runtime_inspection; no accuracy or stability qualification',
    scope='Custom controllable inference host; current competition-matched replay/training/evaluation unchanged.',
    context_ceiling=C,
    proposed_policy=dict(
        normal_pre_request_compaction_threshold=normal,
        emergency_no_actor_admission_threshold=emergency,
        pre_request_count='Exact rendered next actor request after incorporating tool responses; includes templates, task, tools and retained history.',
        actor_generation='Dynamically clamp to remaining context, subject to host cap; compact earlier if the planned completion including reasoning cannot fit.',
        summary_request_input_cap=summary_input_cap,
        summary_request_output_cap=summary_output,
        summary_reasoning_budget=thinking,
        summary_visible_text_planning_budget=summary_text,
        summary_margin=margin,
        summary_budget_note='Proposed planning envelope, not a measured completion guarantee. Total generation cap includes reasoning; visible summary quality and natural completion must be checked.',
        summary_recovery='Summarize older complete event groups in bounded fresh requests. Leave a recent raw tail outside summary input; split oversized groups into referenced chunks. Recount every request and rebuilt actor context.',
        recent_raw_tail_target='4K-6K tokens subject to complete tool-call/result groups and anchored-task size; event count alone cannot enforce a token budget.',
        continuation_input_target='Roughly8K-12K total where anchors permit; quality target, not an enforced truncation rule.',
        persistent_memory='Verbatim original task/constraints plus structured goals, decisions, file identifiers, exact validation evidence, failed approaches and pending action; preserve full logs and retrievable evidence outside context.',
        oversize_tool_response='Preserve full response in durable task-local storage and expose bounded excerpts/references; compact or chunk before actor admission. Do not silently discard bytes.',
        unexpected_generation_length='Do not execute an incomplete tool call. Retain valid completed state, compact, and retry the logical step with room for a complete response.',
        extension_rule='28,672 is a recovery boundary, not a second normal operating target. Raising the normal trigger requires matched long-run quality and failure tests.',
    ),
    installed_runtime_findings=dict(
        public_reference_threshold=14336,
        token_trigger_observation='Latest reported prompt_token_count, with event estimation fallback; excludes newly generated output/tool results until subsequently reflected.',
        interval15='User-initiated invocations, not individual tool calls.',
        summarizer_input='Only text parts from selected events; older tool-call/result parts omitted.',
        current_guard='Clamps output to remaining context; it does not trigger compaction and rebuild a too-large request.',
        submission_contract='Host App compaction settings are not declarative agent YAML settings in the preserved organizer reference.',
    ),
    measurements=dict(
        completed_episodes=measured['completed_full_replay_snapshot']['counts']['episode_status_complete'],
        summary_count=measured['completed_full_replay_snapshot']['counts']['summary_windows'],
        metrics=measured['completed_full_replay_snapshot']['metrics'],
        historical_growth_scope=growth['scope'],
        historical_positive_prompt_growth=growth['positive_prompt_growth_tokens'],
        growth_interpretation='Observed21,898-token jump rules out guaranteeing safety from a percentage threshold alone. These historical deltas mix action/tool content and compaction, and are not isolated tool-response sizes.',
    ),
    arithmetic=dict(
        normal_fraction=normal/C,
        emergency_fraction=emergency/C,
        normal_unused_context=C-normal,
        emergency_unused_context=C-emergency,
        bounded_summary_total=summary_input_cap+summary_output+margin,
        naive_full_prefix_summary_at_normal=normal+summary_output+margin,
        naive_full_prefix_summary_at_emergency=emergency+summary_output+margin,
        illustration=dict(
            assumptions='Exactly8,192 total tokens retained after each compaction;1,000,000 distinct new history tokens; steady-state approximation, not API input-token totals or measured agent behavior.',
            retained_after=8192,
            new_history_tokens=1000000,
            candidates=[dict(trigger=t,new_history_room=t-8192,
                             approximate_compactions=math.ceil(1000000/(t-8192))) for t in (14336,normal)],
        ),
    ),
    qualification_required=[
        'Closed-loop long multi-compaction continuations with same E4B doing compaction; no reference/verifier content in actor context.',
        'Compare matched14,336 and24,576 conditions using solved tasks, constraints retained, repeated failed actions, summary truncation, context errors, total tokens and wall time.',
        'Include sudden oversized observations, large original tasks, long pending edits and interrupted tool-call boundaries.',
        'Train/evaluate the custom policy consistently; the running v11 corpus uses the public14,336 policy and does not qualify24,576 or million-token continuations.',
    ],
    sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in
             (measurement,native,growth_path,root/'benchmarks/official_adk/source-lock.json',
              root/'benchmarks/official_adk/runtime.py',root/'benchmarks/official_adk/README.md')],
    primary_research=[
        dict(url='https://adk.dev/context/compaction/', takeaway='Token trigger plus raw-tail retention; pinned installed source determines exact local semantics.'),
        dict(url='https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/compaction.md',takeaway='Compaction-start headroom and summary request output budget are distinct; prior memory plus recent messages survive.'),
        dict(url='https://www.anthropic.com/research/effective-context-engineering-for-ai-agents',takeaway='Preserve high-recall working memory and recent context; persistent notes and retrieval support longer tasks.'),
    ],
)
output = state/'context-policy-recommendation-20261107.json'
assert not output.exists()
output.write_text(json.dumps(report,indent=2)+'\n')
records = root/'benchmarks/inference_records/performance/e4b_compaction_sft_20261106/task-anchor-three-epoch-v2'
for source in (output, native, Path(__file__)):
    target = records/source.name
    assert not target.exists(), target
    shutil.copyfile(source,target)
    assert target.read_bytes() == source.read_bytes()
print(json.dumps({'status':'arithmetic_checked','summary_input_cap':summary_input_cap,
                  'summary_total_including_margin':C,'recommendation':str(output),
                  'steady_state_illustration':report['arithmetic']['illustration']},indent=2))
