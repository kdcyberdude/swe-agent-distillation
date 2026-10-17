# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.11.16 AS uv
FROM vllm/vllm-openai:v0.30.0
COPY --from=uv /uv /source-uv
COPY wheelhouse /source-wheelhouse
RUN <<'INSTALL_ADK'
set -eu
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git
mkdir /wheelhouse
cp -a /source-wheelhouse/. /wheelhouse/
install -m 755 /source-uv /usr/local/bin/uv
python3 - <<'PY'
import importlib.metadata as m,json,os,sys
from pathlib import Path
names=('torch','torchvision','torchaudio','transformers','triton','vllm','numpy','tokenizers','safetensors')
installed={d.metadata['Name'].lower().replace('_','-') for d in m.distributions()}
versions={n:m.version(n) for n in names if n in installed}
Path('/opt/native-runtime-before.json').write_text(json.dumps(dict(python=sys.executable,path=os.environ['PATH'],versions=versions)))
Path('/opt/native-vllm-python').write_text(sys.executable)
Path('/opt/native-runtime-constraints.txt').write_text(''.join(n+'=='+v+'\n' for n,v in versions.items()))
PY
uv venv --python "$(cat /opt/native-vllm-python)" --system-site-packages /opt/adk
uv pip install --python /opt/adk/bin/python --constraints /opt/native-runtime-constraints.txt --find-links /wheelhouse \
 /wheelhouse/adk_eval_core-0.1.0-py3-none-any.whl /wheelhouse/adk_submission-0.2.13-py3-none-any.whl \
 /wheelhouse/google_adk-1.36.1-py3-none-any.whl /wheelhouse/google_genai-2.11.0-py3-none-any.whl \
 litellm==1.82.4 fastapi==0.136.0 starlette==0.52.1 pytest==8.4.2 docker==7.1.0 pandas==2.3.3
# uv's resolver does not reuse inherited CUDA wheels. Swegemma uses the native
# inherited Torch/vision/Transformers/Accelerate; check its requirements below.
uv pip install --python /opt/adk/bin/python --no-deps /wheelhouse/swegemma-0.2.11-py3-none-any.whl
/opt/adk/bin/python - <<'PY'
import importlib.metadata as m
from packaging.requirements import Requirement
for name in ('swegemma','adk-submission','adk-eval-core','google-adk','google-genai','litellm'):
    for text in m.requires(name) or []:
        requirement=Requirement(text)
        if requirement.marker is None or requirement.marker.evaluate({'extra':''}):
            assert m.version(requirement.name) in requirement.specifier,(name,text,m.version(requirement.name))
PY
python3 - <<'PY'
import importlib.metadata as m,json
from pathlib import Path
before=json.loads(Path('/opt/native-runtime-before.json').read_text())
assert before['versions']=={n:m.version(n) for n in before['versions']},'Native vLLM environment changed'
PY

INSTALL_ADK
ENV PATH="/opt/adk/bin:${PATH}"
