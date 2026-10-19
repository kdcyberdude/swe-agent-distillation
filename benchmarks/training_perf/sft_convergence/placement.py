"""Complete only the two Gemma4 vision tensors omitted by the balanced planner."""
from contextlib import contextmanager
from functools import wraps

VISION_BUFFERS = {'model.vision_tower.std_bias', 'model.vision_tower.std_scale'}


def complete(device_map, names):
    missing = {name for name in names if not any(key == '' or name == key or name.startswith(key+'.')
                                                for key in device_map)}
    if not missing:
        return device_map
    if not missing <= VISION_BUFFERS:
        raise ValueError('Balanced map has other missing tensors: ' + str(sorted(missing)))
    vision = [(key, device) for key, device in device_map.items() if key.startswith('model.vision_tower.')]
    if not vision:
        raise ValueError('No planned vision device for its omitted affine tensors')
    return {**device_map, 'model.vision_tower': vision[0][1]}


@contextmanager
def binding(result):
    from transformers.integrations import accelerate
    original = accelerate.dispatch_model
    @wraps(original)
    def dispatch(model, device_map, **kwargs):
        names = list(model.state_dict())
        updated = complete(device_map, names)
        result['placement_completion'] = {key: str(value) for key, value in updated.items() if key not in device_map}
        return original(model, device_map=updated, **kwargs)
    accelerate.dispatch_model = dispatch
    try:
        yield
    finally:
        accelerate.dispatch_model = original
