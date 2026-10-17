import json

import pytest

from inference_adk_qwen_native_snapshot_v3 import run,seed_cache
from inference_adk_request_screen import sha


def test_cache_copy_is_independent_of_preserved_seed(tmp_path):
    seed=tmp_path/'seed';(seed/'cache/triton').mkdir(parents=True);source=seed/'cache/triton/kernel.json';source.write_text('original')
    output=tmp_path/'run';seed_cache(seed,output);target=output/'cache/triton/kernel.json'
    assert target.read_bytes()==source.read_bytes() and target.stat().st_ino!=source.stat().st_ino
    target.write_text('runtime changed');assert source.read_text()=='original'


def test_cache_image_mismatch_stops_before_any_model_boundary(tmp_path):
    seed=tmp_path/'seed';seed.mkdir();manifest=seed/'manifest.json';manifest.write_text(json.dumps(dict(image_id='wrong',files=[])))
    with pytest.raises(ValueError,match='image differs'):
        run(None,dict(cache_seed=str(seed),cache_manifest_sha256=sha(manifest),image_id='expected'))
