"""Transfer one sealed anonymous state descriptor; model bytes never touch disk."""
import array
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import uuid

from small_sft62_ram_quality import sealed_state


class Receiver:
    def __init__(self):
        self.path = Path('/tmp')/f'sft62-{os.getpid()}-{uuid.uuid4().hex[:16]}.sock'
        self.token = uuid.uuid4().hex
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.socket.bind(str(self.path))
        self.socket.listen(1)
        self.socket.settimeout(.2)

    def receive(self, expected_pid):
        try:
            connection, _ = self.socket.accept()
        except socket.timeout:
            return None
        descriptors = []
        try:
            with connection:
                connection.settimeout(5)
                pid, uid, _ = struct.unpack('3i', connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                payload, ancillary, flags, _ = connection.recvmsg(4096, socket.CMSG_SPACE(4))
                for level, kind, data in ancillary:
                    if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                        items = array.array('i')
                        items.frombytes(data)
                        descriptors.extend(items)
                record = json.loads(payload)
                if (flags or len(descriptors) != 1 or pid != expected_pid or uid != os.getuid()
                        or record.get('token') != self.token or record.get('optimizer_step') != 17):
                    raise ValueError('One actual owned rank2 update17 descriptor required')
                connection.send(b'1')
                return descriptors.pop(), record
        finally:
            for descriptor in descriptors:
                os.close(descriptor)

    def close(self):
        self.socket.close()
        self.path.unlink()


def send_state(tensors, metadata_path, path, token):
    with sealed_state(tensors) as descriptor, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as connection:
        record = dict(token=token, optimizer_step=17,
            state_sha256=hashlib.sha256(Path('/proc/self/fd', str(descriptor)).read_bytes()).hexdigest(),
            metadata_sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest())
        payload = json.dumps(record).encode()
        connection.settimeout(10)
        connection.connect(str(path))
        sent = connection.sendmsg([payload], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array('i', [descriptor]))])
        if sent != len(payload) or connection.recv(1) != b'1':
            raise RuntimeError('Anonymous state descriptor was not acknowledged')
