---
name: terminal-rendering
description: Repair Rich console output, Unicode cell widths, wrapping/cropping, tables, panels, Markdown, syntax highlighting, ANSI and styles. Use for terminal layout, measurement and text-rendering bugs.
---

Choose the path first: terminal capability/lifecycle, object protocol, style propagation, or text geometry/parser. Locate the responsible public symbol and nearest test. If the issue spelling is absent, search semantic neighbors before adding another method.

Terminal capability, color/ANSI support, animation/interactivity, and explicit disabling are separate decisions. Trace Console policy into consumers and reuse its injectable environment and overrides. Check unset/disabled/enabled inputs and terminal/nonterminal streams. For empty or disabled output, inspect start, refresh, stop, cursor effects, and trailing newlines.

For wrappers, inspect inherited methods before relying on __getattr__. Preserve wrapped capabilities. For inspection/repr, separate sentinel identity, equality, and truthiness; unusual metadata may require type-checked fallbacks. Use a tiny custom object reproduction.

For settings, follow explicit and implicit component creation, copying, and rendering. Preserve explicit child overrides. Trace style composition across text, padding, borders, titles, and subtitles; replacing a base style may erase another layer.

Keep string offsets, grapheme spans, cell widths, and control bytes distinct. Preserve Text length and span-index contracts. Trace helpers into measurement, splitting, wrapping, and cropping; disconnected helpers cannot repair consumers. Every scanner branch must consume input or finish. Check empty input, trailing specials, and repeated joiners/selectors under a timeout. Compare fast paths against general behavior at range boundaries.

Use fixed-width Console/StringIO settings, repr(output), and span/style assertions. Reproduce the behavior before and after editing, run the nearest tests, and inspect the actual diff. Passing nearby tests with an empty patch does not establish a fix; preserve snapshots and assertions.
