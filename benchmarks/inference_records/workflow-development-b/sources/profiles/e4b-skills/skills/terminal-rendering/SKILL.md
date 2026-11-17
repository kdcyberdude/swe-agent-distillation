---
name: terminal-rendering
description: Repair Rich console output, Unicode cell widths, wrapping/cropping, tables, panels, Markdown, syntax highlighting, ANSI and styles. Use for terminal layout, measurement and text-rendering bugs.
---

Locate the producing renderable and follow its measurement/rendering path through
rich/ to the segments/text emitted to Console. Inspect nearby tests for a fixed
console width, color system, record=True or StringIO output. Reproduce using the
same deterministic console settings instead of relying on the host terminal.

Keep four quantities separate: Python string indices, grapheme content, terminal
cell width, and ANSI/control bytes. Use existing cell-width, segment and text
helpers. len(text) is not generally terminal width; deleting escape sequences or
slicing styled text blindly can corrupt output. Preserve style spans and link
metadata when splitting, joining, padding or cropping.

For layout bugs, compare measurement constraints with actual rendered width.
Account for padding, borders and separators exactly once. Check narrow widths,
an empty value and a Unicode/wide-character example when relevant. For tables,
find where widths are allocated before modifying final output; for Markdown,
separate parsing/token handling from console rendering.

For ANSI issues, inspect the existing decoder/parser and its state transitions;
avoid a broad replacement regex without reproducing the failing sequence. For
style bugs, trace style composition and reset behavior using existing helpers.

After a minimal source change, compare repr() of focused output so spaces and
escape bytes are visible, then run the nearest existing tests. Do not change
expected snapshots or normalize away the behavior the issue asks to preserve.
