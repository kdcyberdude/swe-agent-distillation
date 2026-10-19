"""Use the unchanged public/repeat closure gates plus local/global PP witnesses."""
from audit_MTP_bootstrap import audit
from inference_adk_31b_mtp_local_bootstrap import EXTENSION,validate_runtime


if __name__=='__main__':
    audit(label='adk-31b-MTP-local-bootstrap-20261018-v1',stem='MTP_local_bootstrap',
        worker_extension=EXTENSION,runtime_validator=validate_runtime)
