---
name: api-schema
description: Repair FastAPI parameter parsing, Pydantic validation, response serialization, JSON Schema and OpenAPI behavior. Use for body/query/path/header/cookie fields, response models and schema compatibility.
---

Trace the value through the actual pipeline: route declaration -> field creation
and dependency analysis -> request validation -> endpoint -> response validation
and serialization -> OpenAPI generation. Change the stage responsible for the
reported behavior; a schema display error and a runtime validation error may have
different causes.

Start with a narrow search in fastapi/ and tests/ for the issue's symbol. Inspect
nearby parametrized tests and the project's Pydantic compatibility helpers before
using a Pydantic API. Check the installed Pydantic major version and support
policy from project files. Do not assume a modern API exists at this base commit.

Reproduce with a minimal FastAPI app and TestClient using the reported annotation
and endpoint. Check both the HTTP result and app.openapi() when both matter. For
validation, distinguish missing from explicit None, default from required,
aliases from Python names, and single values from sequences. Preserve status
codes, error locations and serialization behavior outside the requested case.

For schema changes, follow references and component definitions. Prefer the
existing schema builder/compatibility layer to post-processing the whole schema.
For response fixes, check validation and exclusion options already passed through
the relevant call chain. Do not bypass validation merely to suppress an error.

After editing, run the nearest existing tests plus the minimal reproduction.
Consider one adjacent boundary case supported by the code, such as absent/present,
scalar/list or alias/name. Avoid broad refactors and unrelated schema rewrites.
