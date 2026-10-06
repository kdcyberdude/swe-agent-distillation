"""Only original coordinator OMP/MKL4 admission; preserved V1 startup source."""
from contextlib import contextmanager
import native_CURRENT_assigned_six_preparation_parent_support_v1 as __source

globals().update({name: value for name, value in vars(__source).items() if not name.startswith('__')})
c.require(__source._validate_manifest.__code__.co_consts.count('2') == 1,
    'One mistaken coordinator thread constant required for exact metadata repair')
_validate_manifest = _bind(__source._validate_manifest, globals(), {'2': '4'})
prepared_backing = contextmanager(_bind(__source.prepared_backing.__wrapped__, globals()))
