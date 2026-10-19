# Native context reserve and recent-event retention

CPU480 extracts seven public Google ADK package files (197,769bytes) from the
immutable serving image and exits0 after2.88seconds. All file hashes and the
queue/source snapshots are retained. The actual native/seeded/native package
witness identifies Google ADK1.36.1 in all three controls. No private prompts,
request parameters, tool arguments, model outputs or verifier content are
copied into this diagnostic.

The independent V478 closure confirms V476's34.0825–34.3471% useful MFU and
rejects its clean-screen gate: two measured context failures and one measured
task error remain. Current storage admission is available on Alex; the old
system-disk exception is unnecessary. This investigation targets the remaining
context correctness problem without changing any guard or serving policy.

The [scalar-only case receipt](observed_case_metadata.json) concerns canonical
#109 `rich_3454`. The original reserve is512output tokens plus256safety tokens,
so the32,768combined ceiling admits at most32,000input tokens. The failed
actor request has32,219input tokens,219over that admission bound. Its most
recent native summary successfully completed about0.50seconds earlier, using
1,114prompt and661generated tokens at a13K threshold. Both reserve and ceiling
remain unchanged.

The assembled failed request contains two large completed tool-call structures,
73,206and52,825characters; together all function-call structures occupy126,148
characters. These are structural lengths, not copied payloads or token counts.
Successful compaction therefore did not guarantee that the next assembled
request fit the original reserve. This is evidence from one failed task and
does not attribute every campaign failure.

The captured1.36.1 code selects a prefix for summarization while retaining a
configured number of recent raw events, with call/response pairing protection.
The public [ADK compaction documentation](https://adk.dev/context/compaction/)
also describes raw-event retention. The current
[upstream source](https://github.com/google/adk-python/blob/main/src/google/adk/apps/compaction.py)
has evolved; its behavior must not be substituted for this pinned image.

The [CPU483 witness](tail_witness_v483.json) exits0 after4.88seconds and passes
all seven actual-native cases, using synthetic events and a deterministic fake
summary. Thresholds14K/13K/12K/11K/1K all retain the same five raw events and both
large completed tool calls (120,000synthetic command characters). The retention3
selection-only comparison retains50,000characters; the pending-call case
preserves its unresolved call even with zero requested raw retention. Every
original session event remains unchanged. Thus threshold decreases alone do
not shrink this retained suffix in the pinned implementation.

Repeated-letter payloads are not32K token workloads, and the retention3
comparison establishes neither token fit nor quality. No serving setting is
enabled. The test waited for the existing controlled stage-profile reservation
and made no model or tool calls. Its full queue/source/runtime evidence and
actual terminal receipt are retained.

Automatic review rejected an earlier command that would have printed request
parameter dictionaries. The completed alternative extracted only numeric
counts, timestamps and enumerated/structural metadata. No further private
payload access is required. Any later recovery proposal must keep the original
inputs, guard, pending tool calls and quality contract, and qualify its actual
behavior before serving use. No recovery, quality or sustained-MFU pass is
claimed here.
