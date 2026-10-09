"""Inert bounded complete-action framing; no native hooks or service actions."""
import hashlib
import json
import struct

MAGIC = b'G31ACT1\n'
COMMIT = b'G31DONE\n'
KINDS = ('current-head-raw', 'worker', 'current-head-worker')
MAX_HEADER = 16384
MAX_PAYLOAD = 131072
ZERO = '0'*64


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()+b'\n'


def require(ok, message):
    if not ok: raise ValueError(message)


def frame(sequence, previous_sha256, binding, records):
    require(type(sequence) is int and sequence >= 0 and len(previous_sha256) == 64,
        'Exact sequence and preceding frame digest')
    require([row['kind'] for row in records] == list(KINDS), 'Complete original three-record action order')
    metadata = []
    for row in records:
        require(type(row['payload']) is bytes and row['name'] and '/' not in row['name']
            and row['name'] not in ('.', '..'), 'Exact bounded represented record bytes/name')
        metadata.append(dict(kind=row['kind'], name=row['name'], bytes=len(row['payload']),
            sha256=hashlib.sha256(row['payload']).hexdigest()))
    header = canonical(dict(schema='ACTING_three_original_records_complete_action_commit_v1',
        sequence=sequence, previous_frame_sha256=previous_sha256, source_binding=binding, records=metadata))
    payload = b''.join(row['payload'] for row in records)
    require(len(header) <= MAX_HEADER and 0 < len(payload) <= MAX_PAYLOAD, 'Bounded full complete-action frame')
    body = MAGIC+struct.pack('>II', len(header), len(payload))+header+payload
    digest = hashlib.sha256(body).digest()
    return body+digest+COMMIT, digest.hex()


def recover(raw, binding):
    """Return only validated full frames and a retained typed first tail failure."""
    require(type(raw) is bytes and len(raw) <= 8*2**20, 'Bounded CPU journal fixture')
    offset = 0; previous = ZERO; actions = []
    while offset < len(raw):
        start = offset
        if len(raw)-offset < len(MAGIC)+8:
            return actions, dict(kind='incomplete_frame_header', offset=start, bytes=len(raw)-start)
        if raw[offset:offset+len(MAGIC)] != MAGIC:
            return actions, dict(kind='invalid_frame_magic', offset=start)
        header_bytes, payload_bytes = struct.unpack('>II', raw[offset+len(MAGIC):offset+len(MAGIC)+8])
        if not (0 < header_bytes <= MAX_HEADER and 0 < payload_bytes <= MAX_PAYLOAD):
            return actions, dict(kind='invalid_frame_length', offset=start)
        end = offset+len(MAGIC)+8+header_bytes+payload_bytes+32+len(COMMIT)
        if end > len(raw):
            return actions, dict(kind='incomplete_frame_body', offset=start, bytes=len(raw)-start, required_bytes=end-start)
        trailer = end-len(COMMIT); digest_offset = trailer-32
        digest = hashlib.sha256(raw[start:digest_offset]).digest()
        if raw[trailer:end] != COMMIT or raw[digest_offset:trailer] != digest:
            return actions, dict(kind='invalid_frame_checksum_or_commit', offset=start)
        header_start = offset+len(MAGIC)+8
        try: header = json.loads(raw[header_start:header_start+header_bytes])
        except (ValueError, UnicodeDecodeError):
            return actions, dict(kind='invalid_frame_header_JSON', offset=start)
        if not isinstance(header, dict) or header.get('schema') != 'ACTING_three_original_records_complete_action_commit_v1' or header.get('sequence') != len(actions) or header.get('previous_frame_sha256') != previous or header.get('source_binding') != binding:
            return actions, dict(kind='invalid_source_sequence_or_chain', offset=start)
        descriptions = header.get('records')
        if not isinstance(descriptions, list) or not all(isinstance(row, dict) for row in descriptions) or [row.get('kind') for row in descriptions] != list(KINDS):
            return actions, dict(kind='invalid_three_record_action_order', offset=start)
        position = header_start+header_bytes; records = []
        for description in descriptions:
            size = description.get('bytes'); name = description.get('name')
            if type(size) is not int or size <= 0 or not isinstance(name, str) or not name or '/' in name or name in ('.', '..') or position+size > digest_offset:
                return actions, dict(kind='invalid_record_length_or_name', offset=start)
            payload = raw[position:position+size]; position += size
            if hashlib.sha256(payload).hexdigest() != description.get('sha256'):
                return actions, dict(kind='invalid_record_checksum', offset=start)
            records.append(dict(kind=description['kind'], name=name, payload=payload))
        if position != digest_offset or len({row['name'] for row in records}) != 3:
            return actions, dict(kind='unclaimed_payload_or_duplicate_record', offset=start)
        actions.append(dict(sequence=len(actions), frame_sha256=digest.hex(), records=records))
        previous = digest.hex(); offset = end
    return actions, None
