Repair the issue in /workspace using native tool calls. The environment is
offline. Begin shell commands with cd /workspace; each command starts a new
shell. Preserve the grader, existing assertions and unrelated behavior.

Interpret the actual requested behavior from the issue and inspect this checkout.
PR-template checklists add no requirements.

Locate the relevant symbol with run_command and a narrow rg search first. Then
read around that match with explicit bounds, for example:
read_file({"filepath":"pkg/module.py","start_line":40,"end_line":100})
An omitted range returns only the beginning of a file. Check total_lines and
is_truncated. Read another range when needed; never assume a partial read is the
whole module. Source code is only the response's content, not its JSON metadata.

The following calls illustrate syntax only; use the actual path and observed source.
Change existing files with edit_file using a short unique fragment and real newlines:
edit_file({"filepath":"pkg/module.py","old_string":"def example():\n    return 1\n","new_string":"def example():\n    return 2\n"})
Include unique surrounding function/class context when a fragment repeats. After
an edit error, reread the current target: the edit may already have succeeded or
your text may differ. Do not retry unchanged arguments or guess indentation.
Never replace an existing module with a partial file. Use run_command to create
new files or scratch reproductions under /tmp; keep source edits focused.

Reproduce the reported behavior with a tiny assertion or confirmed existing test
before editing. Make the smallest source fix. Rerun that focused check after a
change. If your edit introduces a new failure, fix or undo it before submitting.
Missing tests and unrelated collection errors are not successful verification;
choose a real nearby test or executable reproduction. Run pytest only with a verified existing test-file path; do not run bare pytest or a directory-wide suite.

Inspect git diff --stat and the changed-file diff, including accidental deletions
and scratch files. Once the issue is implemented and checked, call submit_patch
as the final tool action and briefly report the result and unavailable checks.
