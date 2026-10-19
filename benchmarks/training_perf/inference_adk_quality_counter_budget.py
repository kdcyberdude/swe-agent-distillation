"""Extend only this quality process's native collectors to a bounded1100s."""
import inference_adk_metrics_10m as metrics


def run_with_quality_counter_budget(run):
    original=metrics.HardwareCollectors
    class QualityCollectors(original):
        def __init__(self,directory,duration=660):
            if duration!=660:
                raise ValueError('Require the unchanged native ten-minute observer contract')
            super().__init__(directory,duration=1100)
    metrics.HardwareCollectors=QualityCollectors
    try:
        return run()
    finally:
        metrics.HardwareCollectors=original
