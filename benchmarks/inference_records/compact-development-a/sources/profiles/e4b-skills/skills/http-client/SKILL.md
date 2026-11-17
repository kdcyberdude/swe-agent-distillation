---
name: http-client
description: Repair Requests and HTTPX URL preparation, query encoding, headers, cookies, authentication, redirects, responses, streaming and transport errors. Use for HTTP client behavior and compatibility issues.
---

Follow the request lifecycle in this checkout: user input -> prepared request or
request model -> session/client defaults -> transport -> response -> redirects
and body consumption. Locate the named method and nearby tests before changing
behavior. Requests and HTTPX have different APIs; follow the repository in front
of you rather than translating code from memory.

Prefer an offline reproduction: prepare a request and inspect its URL, headers
and body, construct a response directly, or use an existing mock transport/local
fixture. External network failures are not evidence that a code fix failed.
Do not remove a real failing test or invent a passing network result.

For encoding, distinguish str/bytes, percent-encoded/raw data, charset decoding,
and query/form/JSON bodies. Avoid double encoding and preserve reserved characters
according to the existing contract. For headers and cookies, use the project's
case-insensitive containers and cookie-jar helpers; dictionaries may discard
duplicates, domain/path rules or ordering.

For redirects/authentication, inspect method/body reuse, origin changes and
credential stripping. Preserve security-sensitive defaults. For streaming, trace
consumption, closure and exceptions; consuming a stream to inspect it may change
subsequent behavior. Validate cleanup on the failing path when relevant.

Patch the responsible preparation/transport/response layer. Rerun the focused
reproduction and existing nearby tests. Check one relevant boundary such as an
empty value, non-ASCII text, a repeated query parameter or a consumed stream.
