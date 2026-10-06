"""ROOT-only local V2 binding; original numerical and terminal gates unchanged."""
import root_close_actual_V8_local8767_profile_v1 as source_local_closure
from root_close_actual_V8_global8767_profile_v2 import bind_closure

globals().update({name: value for name, value in vars(source_local_closure).items() if not name.startswith('__')})
IDENT = 'V8LOCAL8767PROFILE5090V2'
PACKET_SHA = '22d0488eabe903c7edc93e4f22b17bbd4d80e695f14dd5ebd4dcf424922f3c2c'
ROOT_CHECK_SHA = 'd549f9ece6a5bff6acef6d79d498b9ff6d02329c1a4b40dee531021d01d397a6'
EXPECTED_OWNER = None
bind_closure(source_local_closure, globals(), 'local')

if __name__ == '__main__': main()
