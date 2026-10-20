"""Read-only guard: backend10 must be disabled and its ComfyUI port closed."""
import errno,hashlib,re,socket
from pathlib import Path
CONFIG=Path('/wdc/luxe/SwarmUI/Data/Backends.fds')


def backend(text):
    match=re.search(r'(?ms)^10:\n(.*?)(?=^\d+:\n|\Z)',text);assert match,'Expected backend10 configuration'
    block=match.group(1)
    assert '\ttype: comfyui_selfstart' in block and '\t\tGPU_ID: 6' in block and '--port 7006' in block,'Backend identity changed'
    assert '\tenabled: false' in block,'GPU6 backend10 is still enabled'
    return dict(backend_id=10,physical_GPU=6,ComfyUI_port=7006,enabled=False,configuration=str(CONFIG),
        target_block_sha256=hashlib.sha256(block.encode()).hexdigest())


def check():
    proof=backend(CONFIG.read_text())
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as client:
        client.settimeout(1);code=client.connect_ex(('127.0.0.1',7006))
    assert code==errno.ECONNREFUSED,'ComfyUI7006 is running or its shutdown cannot be verified'
    return {**proof,'port_closed':True,'application_changes_made':False}
