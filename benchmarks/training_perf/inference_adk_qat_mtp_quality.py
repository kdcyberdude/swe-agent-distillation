"""Full original functional quality campaign for the verified native MTP4 target."""
import argparse
import json
from pathlib import Path
import shutil

from inference_adk_qat_mtp_adk import validate_inputs
from inference_adk_qat_quality import campaign, inputs
from inference_adk_qat_run import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    # This campaign creates no ADK workspaces. Its bounded caches/records need
    # separate admission; the ADK64GiB startup/16GiB runtime guards stay intact.
    assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 24 * 2**30
    validate_inputs(spec, draft_tokens=4)
    inputs(spec['quality'])
    run(args, functional_campaign=lambda config, directory: campaign(spec, config, directory))
