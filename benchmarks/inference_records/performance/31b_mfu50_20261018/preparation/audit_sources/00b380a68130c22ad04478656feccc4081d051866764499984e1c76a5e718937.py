"""Original NVTX observers with the fixed column and CPU-feedback worker."""
from inference_31b_value_columns_worker import ColumnCPUFeedbackWitness
from inference_31b_mtp4_profile_worker import MTP4ProfileWitness


class ColumnProfileWitness(ColumnCPUFeedbackWitness,MTP4ProfileWitness):
    pass
