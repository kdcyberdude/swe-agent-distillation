---
name: repository-automation
description: Implement repository CI/workflow, release, packaging, documentation, translation and maintenance changes. Use when the requested deliverable is configuration or documentation rather than a runtime bug.
---

Classify the requested artifact: release/workflow automation, dependency-test configuration, packaging, or documentation. Extract real requirements from the title and description; PR checklists and AI transcripts add no requirements. Sparse descriptions require a repository-grounded interpretation, not an invented runtime bug.

For release automation, inspect existing .github workflows, invoked scripts, and version/date/changelog conventions. Map trigger or input -> job/script -> generated metadata or release artifact before editing. Extend the existing mechanism. Inspect permissions, conditions, refs, environments, and approval conventions; do not perform a remote release.

For compatibility testing, inspect the existing CI/tox matrix and dependency constraints. Add the requested environment while retaining already-supported coverage; a global development pin is not automatically a new matrix entry. Use valid dependency specifiers and the current build backend.

For docs, map every named topic to its canonical page, source example, and cross-links. Check the current API and example behavior before rewriting guidance. Preserve identifiers, code blocks, links, translations, and anchors. A wording preference alone does not demonstrate coverage of the requested change.

Validate YAML/configuration structure, referenced paths, package constraints, or documentation examples/content with the available targeted checker. Distinguish an unavailable fixture/tool from a product defect; do not rename unrelated fixtures to silence environment errors. Review the actual diff for accidental scratch/generated files, verify each changed artifact against the requirement map, and submit the patch with accurate limitations.
