"""Additive local namespace successor; original local math/profile body unchanged."""
import V8_local8767_profile_component_v1 as source_local_profile
from V8_global8767_profile_component_v2 import bind_namespace

globals().update({name: value for name, value in vars(source_local_profile).items() if not name.startswith('__')})
IDENT = 'V8LOCAL8767PROFILE5090V2'
UNIT = 'grpo-lab-v8local8767profile5090v2.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/V8_local8767_profile_component_v2.json'
bind_namespace(source_local_profile, globals(), 29822, 29832)

if __name__ == '__main__': main()
