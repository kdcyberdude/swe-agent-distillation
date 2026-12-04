"""Original full actual-input FP64 VJP screen on the changed SM89 primal."""
from pathlib import Path

import small_sft62_frost_vjp_probe as original
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    source = replace_exact(Path(original.__file__).read_text(), [
        ('import small_sft62_frost_attention as candidate','import small_sft62_headsplit_attention as candidate'),
        ('torch.cuda.set_device(0)','torch.cuda.set_device(2)'),
        ('torch.cuda.get_device_properties(0)','torch.cuda.get_device_properties(2)'),
        ('UUIDS[0].lower()','UUIDS[2].lower()'),
        ('Actual fast0 UUID required','Actual source2 UUID required; represented input is the retained physical0 document'),
        ('/prop.total_memory, 0)','/prop.total_memory, 2)'),
        ('torch.cuda.memory_stats(0)','torch.cuda.memory_stats(2)'),
        ('Both GPU backward calls compute every original full dP/dQ/dK/dV product.',
         'Both SM89 GPU backward calls compute every original full dP/dQ/dK/dV product. Physical0 actual fixture reused on source2 for operation accuracy, not a natural source2 workload/performance claim.')])
    exec(compile(source,__file__+':FP64','exec'),globals())
