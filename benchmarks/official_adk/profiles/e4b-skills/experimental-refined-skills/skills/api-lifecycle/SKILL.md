---
name: api-lifecycle
description: Repair FastAPI dependency injection, security scopes, route composition, async execution, exception handling, lifespan and cleanup. Use when request order, caching, context managers or router inclusion changes behavior.
---

Map the relevant stages: registration/router inclusion, dependency graph construction, resolution, endpoint, response, background tasks, and cleanup. Locate the existing helper and nearby tests before adding another path.

For callable issues, distinguish three things: the object declared and invoked, the object inspected for its execution kind, and the object providing signature/annotation context. Wrappers and partial applications can affect them differently. Preserve bound arguments, wrapper behavior, and dependency identity when inspecting another callable. Never execute a dependency merely to discover whether it is async or a generator. Distinguish classes, callable instances, functions, coroutine functions, generators, and async generators before inspecting __call__. Follow the checkout's existing unwrap and compatibility helpers; do not invent attribute heuristics. Test a small composition of wrappers/partials and a repeated request when caching matters.

For annotations, compare the signature's origin with the namespace used to evaluate string annotations. Check nested wrappers and return annotations when applicable.

For yield dependencies/lifespan, record entry/exit events on success and failure. Check cleanup exactly once and the required response/background ordering. For caching, separate callable identity, scopes, use_cache, and lifecycle scope before changing a key.

For routing, trace prefix, path, dependencies and metadata through nested inclusion. For security, preserve credential errors and scope propagation. Patch the existing responsible stage. Run the focused reproduction and nearby tests; do not infer correctness from unrelated passing tests.
