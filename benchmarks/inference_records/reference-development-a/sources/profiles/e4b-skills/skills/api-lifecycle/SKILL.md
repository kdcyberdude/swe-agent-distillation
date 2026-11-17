---
name: api-lifecycle
description: Repair FastAPI dependency injection, security scopes, route composition, async execution, exception handling, lifespan and cleanup. Use when request order, caching, context managers or router inclusion changes behavior.
---

Map the lifecycle relevant to the issue before editing: registration and router
inclusion, dependency graph construction, dependency resolution, endpoint call,
response handling, background tasks, and cleanup. Search for the named API in
fastapi/ and inspect its existing tests. Use current project code as the source
of truth for framework and Python-version compatibility.

Reproduce with the smallest app and an event list recording ordering/counts.
For yield dependencies or lifespan managers, verify entry and exit on both the
normal and failing path. For caching, distinguish callable identity, arguments,
security scopes, and use_cache before changing a cache key. For async behavior,
follow existing context-manager/threadpool helpers; do not call a coroutine as a
regular function or run a nested event loop inside an existing loop.

For routing issues, trace how prefix, path, parameters, dependencies and metadata
combine during include_router. Check an existing nested-router example. Preserve
the documented treatment of empty paths and avoid substring-based path rewrites.
For security, preserve credential extraction, failure status and scope propagation.
Do not disable checks to make the example work.

Patch the responsible helper or propagation point rather than duplicating a
branch across callers. Rerun the reproduction and nearby lifecycle/routing tests.
If resources are involved, verify cleanup occurs exactly once on failure as well
as success. Keep unrelated endpoint and dependency behavior intact.
