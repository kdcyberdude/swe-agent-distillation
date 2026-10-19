"""RPC reads early-installed real compiled observer buffers; no late hooks."""
from native_export import E2BNativePrefillExport
from early_observer import arm,take

class E2BNumericalCapture(E2BNativePrefillExport):
    def e2b_numerical_arm(self):return arm(self)
    def e2b_numerical_take(self,expected_position,expected_invocations):return take(self,expected_position,expected_invocations)
