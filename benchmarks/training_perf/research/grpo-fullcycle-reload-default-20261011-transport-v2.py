"""Version-guarded peer transport; no donor writer until matching retirement."""
import hashlib
import importlib.util
from pathlib import Path

PATH=Path(__file__).with_name('grpo-fullcycle-reload-default-20261011-transport-v1.py')
PIN='c015bd202492b2154cf8b64161828fb58ac7834252aec142cd2730870d85d969'
if hashlib.sha256(PATH.read_bytes()).hexdigest()!=PIN:
    raise ValueError('Frozen original peer transport changed')
spec=importlib.util.spec_from_file_location('retained_peer_v1',PATH)
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)


class PeerExport(original.PeerExport):
    def __init__(self,*args,source_version=None,version_guard=None,**kwargs):
        original.require(kwargs.get('enabled') is True,'Versioned peer transport default off')
        original.require(source_version is not None and callable(version_guard),
                         'Explicit donor snapshot version and exclusive writer guard')
        self.source_version,self.version_guard=source_version,version_guard
        self.check_version()
        super().__init__(*args,**kwargs)
        self.message['source_version']=source_version

    def check_version(self):
        original.require(self.version_guard()==dict(source_version=self.source_version,
            donor_writes_disabled=True,asynchronous_optimizer_writers=0),
            'Same donor version; forbid all donor writes through peer+IPC retirement ACK')

    def retire(self,acknowledgement):
        self.check_version()  # Mutation is different from storage lifetime.
        super().retire(acknowledgement)


def receive_owned(*args,source_version=None,**kwargs):
    original.require(kwargs.get('enabled') is True,'Versioned receiver default off')
    message=args[2] if len(args)>=3 else kwargs['message']
    original.require(source_version is not None and message['source_version']==source_version,
                     'Exact transported donor version')
    return original.receive_owned(*args,**kwargs)
