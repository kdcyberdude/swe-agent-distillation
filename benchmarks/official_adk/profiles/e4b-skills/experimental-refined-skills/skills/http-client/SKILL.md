---
name: http-client
description: Repair Requests and HTTPX URL preparation, query encoding, headers, cookies, authentication, redirects, responses, streaming and transport errors. Use for HTTP client behavior and compatibility issues.
---

Route by requested deliverable: CI, dependency matrices, packaging, or documentation belong to repository automation even inside Requests or HTTPX. Inspect this checkout; the implementation may include server/parser code, not just a client.

Follow user input through preparation, session defaults, transport, response, redirects, and consumption. Read the named method and existing tests before editing. Keep URL paths, percent encoding, query/form/JSON data, headers, cookies, and stream lifetimes distinct. Preserve security and compatibility contracts.

For file-like proxies, inspect the capability-detection helper and all its call sites. Runtime protocol/ABC checks and dynamically forwarded attributes can differ. Preserve type narrowing and the ordinary-object path while testing a small forwarding wrapper; do not replace a shared contract with unrelated one-off checks.

Prefer offline checks: prepare requests, inspect URLs/headers/body, construct responses, or use an existing mock transport. Exercise the changed path directly. Missing httpbin fixtures are environment failures; changing fixture names does not repair request semantics. Choose tests that do not require external network services.

For lengths/encoding, distinguish characters from encoded bytes and preserve seek-position/stream handling. For redirects, trace mutation and identity across intermediate and final responses. For streaming or connection handling, check completion, reset, closure, and exceptional exits at their actual owner.

Make the smallest source change, rerun the reproduction and nearby tests, then inspect the diff. Report unavailable checks accurately; never claim verification from a failing collection or remove assertions to pass.
