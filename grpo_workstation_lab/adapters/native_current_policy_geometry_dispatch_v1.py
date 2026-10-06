"""Explicit schema dispatch; an existing PP3 binding is never reinterpreted."""
import fresh_grounded_K6_common_v1 as pp3
import single5090_native_policy_geometry_v1 as pp1

for name, value in pp3.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value


def validate_binding(binding):
    schema = binding.get('schema_version')
    if type(schema) is not int:
        raise ValueError('Explicit integer native policy binding schema required')
    if schema == 1:
        if 'native_policy_geometry' in binding:
            raise ValueError('PP3 schema1 cannot carry a PP1 geometry override')
        return pp3.validate_binding(binding)
    if schema == 2:
        return pp1.validate_binding(binding)
    raise ValueError('Only unchanged PP3 schema1 or explicit all60 PP1 schema2 admitted')


def native_join(binding, body, response):
    validate_binding(binding)
    if binding['schema_version'] == 1:
        return pp3.native_join(binding, body, response)
    from single5090_native_policy_verify_v1 import native_join as pp1_join
    return pp1_join(binding, body, response)


def verify_call(binding, case, http):
    validate_binding(binding)
    if binding['schema_version'] == 1:
        from native_current_head_policy_verify_v1 import verify_call as pp3_verify
        return pp3_verify(binding, case, http)
    from single5090_native_policy_verify_v1 import verify_call as pp1_verify
    return pp1_verify(binding, case, http)
