---
name: repository-automation
description: Implement repository CI/workflow, release, packaging, documentation, translation and maintenance changes. Use when the requested deliverable is configuration or documentation rather than a runtime bug.
---

Extract the requested deliverable from the issue title and description. PR
templates, AI transcripts and unchecked checklists are not separate requirements.
Inspect the existing repository conventions and one nearby workflow or document
before choosing paths or commands. Do not fabricate a runtime bug to fix.

For GitHub Actions, inspect triggers, permissions, job conditions, environments,
checkout/ref handling and how existing scripts are invoked. Preserve the project's
security and release approval model. Prefer adapting an existing script/workflow
over inventing another automation framework. Check YAML structure and referenced
paths locally; do not attempt a remote release or an API call in this offline task.

For packaging, inspect pyproject.toml/setup.cfg and the supported Python versions.
Use the existing build backend and dependency conventions. Do not add dependencies
without evidence that they are required for the requested change.

For docs/translations, find the canonical source and the corresponding target
page, preserve code blocks/links/identifiers, and check relative paths. Implement
the exact requested content change with consistent terminology. Avoid unrelated
rewrites or mechanically changing every matching word in the repository.

Verify with the available project checker or a targeted parser/path/content
check. Explain what could not be executed offline. Inspect the final diff for
accidental generated files and unrelated changes, then submit the actual patch.
