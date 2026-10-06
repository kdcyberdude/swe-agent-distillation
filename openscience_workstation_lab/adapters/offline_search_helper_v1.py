"""Stage the existing static ripgrep in OpenScience's private helper cache."""

from pathlib import Path
import hashlib


HELPER = Path(__file__).resolve().parents[1] / "runtime/helpers/rg-15.2.0"
HELPER_SHA = "e62198eb19b136b88c330af83647b5a962cb99b6b1f066758568f12de1974849"


def stage(private: Path) -> dict:
    data = HELPER.read_bytes()
    if hashlib.sha256(data).hexdigest() != HELPER_SHA:
        raise RuntimeError("Offline ripgrep helper drift")
    target = private / "data/bin/rg"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(data)
    target.chmod(0o500)
    if hashlib.sha256(target.read_bytes()).hexdigest() != HELPER_SHA:
        raise RuntimeError("Staged ripgrep differs")
    return {"source": str(HELPER), "target": str(target), "sha256": HELPER_SHA}
