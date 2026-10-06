"""Three immutable PP1 owners and a fixed per-attempt assignment."""
import hashlib
import json

import native_current_policy_geometry_dispatch_v1 as single

KIND = 'PP1_three_actor_K6_binding_v1'
ASSIGNMENT = [0, 1, 2, 0, 1, 2]


def binding_sha(binding):
    return hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def validate_bundle(bundle):
    single.require(bundle.get('schema_version') == 3 and bundle.get('kind') == KIND
        and bundle.get('root_authorized_once') is True and bundle.get('attempt_actor_indices') == ASSIGNMENT
        and len(bundle.get('actors', [])) == 3, 'Exact three-actor binding and fixed assignment required')
    actors = [single.validate_binding(binding) for binding in bundle['actors']]
    single.require(all(binding['schema_version'] == 2 and binding['policy']['version'] != 'base'
        and binding['policy'] == actors[0]['policy'] and binding['summary'] == actors[0]['summary'] for binding in actors),
        'All three actual PP1 owners need the identical updated policy and frozen summary')
    for key in ('artifact_root', 'owner_path', 'unit', 'base_url'):
        single.require(len({binding['acting'][key] for binding in actors}) == 3, 'Distinct acting owner/endpoint required: ' + key)
    for binding in actors:
        for name in ('acting', 'summary'):
            owner = binding[name]['original_service_owner']
            single.require(owner['unit'] == binding[name]['unit'] and type(owner['main_pid']) is int
                and owner['main_pid'] > 0 and type(owner['main_start_ticks']) is int and owner['main_start_ticks'] > 0
                and type(owner['invocation_id']) is str and bool(owner['invocation_id'])
                and type(owner['control_group']) is str and bool(owner['control_group']), 'Immutable original owner epoch required')
    single.require(len({binding['acting']['original_service_owner']['invocation_id'] for binding in actors}) == 3,
        'Three immutable owner epochs required')
    single.require(len({binding['acting']['workers'][0]['pid'] for binding in actors}) == 3,
        'Distinct actual PP1 worker PIDs required')
    return bundle


def attempt_binding(bundle, index):
    validate_bundle(bundle)
    single.require(type(index) is int and 0 <= index < 6, 'One original attempt index required')
    return bundle['actors'][ASSIGNMENT[index]]


def validate_group_bundle(group, bundle):
    validate_bundle(bundle)
    single.require(group['planned_rollouts'] == 6 and len(group['episodes']) == 6
        and group['actor_binding_bundle'] == bundle and 'binding' not in group
        and len({episode['rollout_id'] for episode in group['episodes']}) == 6,
        'Complete six-attempt group needs its exact explicit owner bundle')
    policy = bundle['actors'][0]['policy']
    single.require((group['policy_version'], group['checkpoint_id']) == (policy['version'], policy['checkpoint']),
        'Combined K6 policy differs from immutable acting export')
    for index, episode in enumerate(group['episodes']):
        binding = attempt_binding(bundle, index)
        single.require(episode['rollout_index'] == index and episode['acting_actor_index'] == ASSIGNMENT[index]
            and episode['acting_binding_sha256'] == binding_sha(binding), 'Original attempt owner/epoch assignment differs')
    return bundle


def case_binding(group, bundle, case, item=None):
    validate_group_bundle(group, bundle)
    index = case['rollout_index']
    binding = attempt_binding(bundle, index)
    episode = group['episodes'][index]
    single.require(case['rollout_id'] == episode['rollout_id'] and case['seed'] == episode['seed']
        and case['acting_actor_index'] == ASSIGNMENT[index] and case['acting_binding_sha256'] == binding_sha(binding),
        'Each original call must select its exact attempt actor/owner epoch')
    if item is not None:
        single.require(item['acting_actor_index'] == case['acting_actor_index']
            and item['acting_binding_sha256'] == case['acting_binding_sha256'], 'Native proof cannot substitute another actor')
    return binding
