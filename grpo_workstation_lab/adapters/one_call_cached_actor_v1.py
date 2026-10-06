"""Fresh #5 FIRST actor against versioned heartbeat cached bridge 1."""

from __future__ import annotations

import one_call_cached_actor as actor

def configure() -> None:
    actor.SERVER_MANIFEST = actor.LAB / "experiments/SAMEENGCACHESERVE1/manifest.json"
    actor.BRIDGE_ID = "SAMEENGCACHESERVE1"


if __name__ == "__main__":
    configure()
    actor.main()
