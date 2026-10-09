"""Existing bounded completion observer plus root-owned realized-head RPC."""
from e2b_sampler_distribution_witness_v4 import DensityWitness
from e2b_cycle_runtime_witness_v1 import CycleWitness


class CompletionWitness(DensityWitness):
    e2b_cycle_runtime_witness_v1 = CycleWitness.e2b_cycle_runtime_witness_v1
