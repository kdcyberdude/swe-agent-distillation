"""Decode only BERT generic data headers; retain invalid timestamps explicitly."""
import json
from pathlib import Path
import struct
import uuid

HERE = Path(__file__).resolve().parent
data = (HERE / 'BERT_region.bin').read_bytes()
header = struct.unpack_from('<5I', data)
offset = 20
rows = []
while offset < 20 + header[3]:
    section = uuid.UUID(bytes_le=data[offset:offset + 16])
    severity, revision, valid, flags, length = struct.unpack_from('<IHBBI', data, offset + 16)
    size = 72 if revision >= 0x300 else 64
    rows.append(dict(offset=offset, section=str(section), severity=severity,
        revision=hex(revision), validation_bits=valid, flags=flags, payload_bytes=length,
        fru_text=data[offset + 44:offset + 64].split(b'\0', 1)[0].decode(errors='replace'),
        timestamp_valid=bool(valid & 4),
        timestamp_hex=data[offset + 64:offset + 72].hex() if size == 72 else None))
    offset += size + length
if offset != 20 + header[3] or offset != len(data):
    raise ValueError('Section lengths do not consume the saved error region')
result = dict(header=dict(zip(['block_status', 'raw_data_offset', 'raw_data_length',
                              'data_length', 'severity'], header)), entries=rows,
    kernel_label='Error records from previous boot',
    qualification='The kernel clears block_status after processing. Timestamp validity must be checked; an invalid or absent timestamp cannot locate the event within the previous boot.')
(HERE / 'decoded_headers.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(sections=len(rows), valid_timestamps=sum(r['timestamp_valid'] for r in rows))))
