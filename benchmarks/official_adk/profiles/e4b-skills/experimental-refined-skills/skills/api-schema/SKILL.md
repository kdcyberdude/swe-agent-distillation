---
name: api-schema
description: Repair FastAPI parameter parsing, Pydantic validation, response serialization, JSON Schema and OpenAPI behavior. Use for body/query/path/header/cookie fields, response models and schema compatibility.
---

Trace declaration -> annotation/field analysis -> transport extraction -> model validation -> serialization -> schema generation. Find where the reported information changes. Read the checkout's Pydantic compatibility layer before using an API.

For request parameters, write down incoming container, transport key, model-input key, value multiplicity, and keys marked consumed before processing extras. These are separate contracts. Determine whether information is lost before Pydantic sees it. Check alias versus Python name, missing versus None, and scalar versus repeated values with a minimal app. Verify container behavior separately for query, headers, cookies and forms. Passing unrelated existing tests does not replace the reported boundary case.

For Annotated/union issues, inspect how the base annotation and metadata travel together; preserve location and validation metadata while classifying the field. Follow existing compatibility helpers.

For schemas, inspect a minimal fragment and its structural role: reference node, schema object, properties mapping, or a user property whose name resembles a schema keyword. Establish where a reference is optional before editing reference declarations or remapping. Avoid broad model-type widening or whole-schema rewriting.

For duplicated fragments, inspect who owns nested dictionaries/lists and whether generating one route or schema mutates another's input. Check repeated generation and shared configuration before changing merge/union logic.

For responses, preserve validation, exclusions and serialization options through the call chain. Test HTTP output and OpenAPI when both matter. Keep status codes and validation locations consistent outside the requested case.
