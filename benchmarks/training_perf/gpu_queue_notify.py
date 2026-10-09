"""Coalesce GPU queue events into the existing active Codex goal over local IPC."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time
import uuid

from websockets.sync.client import unix_connect

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "benchmarks/results/training_perf/gpu_queue"
SOCKET = Path.home() / ".codex/app-server-control/app-server-control.sock"


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


class LocalCodex:
    def __init__(self, connection):
        self.connection, self.sequence = connection, 0

    def request(self, method, params):
        self.sequence += 1
        identity = self.sequence
        self.connection.send(json.dumps({"id": identity, "method": method, "params": params}))
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            message = json.loads(self.connection.recv(timeout=max(.01, deadline - time.monotonic())))
            if message.get("id") == identity:
                if "error" in message:
                    raise RuntimeError(str(message["error"]))
                return message["result"]
        raise TimeoutError("Local Codex IPC timed out")


@contextmanager
def client(socket):
    with unix_connect(str(socket), uri="ws://localhost", open_timeout=5,
                      close_timeout=2, max_size=2**20) as connection:
        rpc = LocalCodex(connection)
        rpc.request("initialize", {"clientInfo": {"name": "gemma_gpu_availability",
            "title": "GPU experiment availability monitor", "version": "0.1"},
            "capabilities": {"experimentalApi": True}})
        connection.send(json.dumps({"method": "initialized"}))
        yield rpc


def goal_state(rpc, thread_id, queue):
    thread = rpc.request("thread/read", {"threadId": thread_id, "includeTurns": False})["thread"]
    if Path(thread["cwd"]).resolve() != ROOT:
        raise ValueError("Notification target is outside the authorized project")
    goal = rpc.request("thread/goal/get", {"threadId": thread_id}).get("goal")
    status = goal["status"] if goal else "no-goal"
    marker = queue / "GOAL_INACTIVE"
    if status != "active":
        marker.write_text(status + "\n")
    else:
        marker.unlink(missing_ok=True)
    return thread["status"]["type"], status


def deliver(rpc, thread_id, message, runtime, event_id):
    # Preserve saved model, access policy and other settings; never create or
    # resume a different thread. Goal continuation respects an already active turn.
    params = {"threadId": thread_id, "input": [{"type": "text", "text": message}],
              "clientUserMessageId": event_id}
    if runtime == "active":
        turns = rpc.request("thread/turns/list", {"threadId": thread_id, "limit": 1,
                            "sortDirection": "desc", "itemsView": "notLoaded"})["data"]
        if not turns or turns[0]["status"] != "inProgress":
            return False
        rpc.request("turn/steer", {**params, "expectedTurnId": turns[0]["id"]})
    elif runtime == "idle":
        rpc.request("turn/start", params)
    else:
        return False
    return True


def pending(queue, offset):
    path = queue / "events.jsonl"
    if not path.exists():
        return [], offset
    events = []
    with path.open("rb") as file:
        file.seek(offset)
        while line := file.readline():
            if not line.endswith(b"\n"):
                break  # Retain a concurrently appended incomplete line.
            events.append(json.loads(line))
            offset = file.tell()
    return events, offset


def important(events):
    return [event for event in events if event["event"] in
            ("job_finished", "job_rejected", "launch_paused") or
            event["event"] == "state_changed" and (event.get("sensing_error") or
            event.get("orphaned_jobs") or any(reason == "free" or underutilized
            for reason, underutilized in event.get("availability", {}).values()))]


def tick(queue, thread_id, socket, cooldown, *, check=False):
    cursor_path = queue / "notify-cursor.json"
    cursor = json.loads(cursor_path.read_text()) if cursor_path.exists() else {"offset": 0, "last_sent": 0}
    events, offset = pending(queue, cursor["offset"])
    selected = important(events)
    reserved = set(cursor.get("reserved_seen", []))
    for event in events:
        reserved.update(i for i, (reason, _) in event.get("availability", {}).items()
                        if reason in ("compute_owned", "lease_reserved", "lab_active"))
    cursor["reserved_seen"] = sorted(reserved)
    with client(socket) as rpc:
        runtime, goal = goal_state(rpc, thread_id, queue)
        sent = False
        if not check and goal == "active" and selected and time.time() - cursor["last_sent"] >= cooldown:
            # Current status summarizes accumulated transitions; omit commands,
            # worker logs, environment values and arbitrary worker-produced text.
            status = json.loads((queue / "status.json").read_text())
            age = time.time() - datetime.fromisoformat(status["utc"]).timestamp()
            if age > 30:
                write(queue / "notify-status.json", {"thread_id": thread_id,
                    "pending_events": len(selected), "error": "Waiting for fresh monitor status"})
                return
            availability = status.get("availability", {})
            free = {i for i, (reason, _) in availability.items() if reason == "free"}
            stalled = sorted(i for i, (_, low) in availability.items() if low)
            # Desktop-only activity flaps are not another useful-work signal.
            actionable = (free - set(cursor.get("last_free", [])) or free & reserved or
                stalled != cursor.get("last_stalled", []) or status.get("sensing_error") or
                status.get("orphaned_jobs") or any(e["event"] != "state_changed" for e in selected))
            if not actionable:
                cursor["offset"] = offset
                write(cursor_path, cursor)
                return
            brief = {key: status.get(key) for key in ("utc", "availability", "paused", "running", "pending", "idle_reason", "sensing_error", "orphaned_jobs")}
            finished = [{key: event.get(key) for key in ("event", "label", "exit_code", "reason", "gpus")}
                        for event in selected if event["event"] != "state_changed"][-12:]
            message = ("[Automated GPU availability event; telemetry for the existing goal, not a new user request.]\n"
                + json.dumps({"queue": str(queue), "status": brief, "completed_or_blocked": finished})
                + "\nContinue the existing optimization objective. Reconcile ready work and resource leases; GPU6 remains excluded.")
            event_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{thread_id}:{queue}:{cursor['offset']}:{offset}"))
            sent = deliver(rpc, thread_id, message, runtime, event_id)
            if sent:
                cursor.update(offset=offset, last_sent=time.time(), last_free=sorted(set(cursor.get("last_free", [])) | free),
                              last_stalled=stalled, reserved_seen=sorted(reserved - free))
                write(cursor_path, cursor)
                with (queue / "notifications.jsonl").open("a") as file:
                    file.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "thread_id": thread_id,
                        "event_id": event_id, "through_offset": offset, "event_count": len(selected), "runtime": runtime}) + "\n")
        elif not check and (not selected or goal != "active"):
            cursor["offset"] = offset
            write(cursor_path, cursor)
    write(queue / "notify-status.json", {"utc": datetime.now(timezone.utc).isoformat(),
        "thread_id": thread_id, "runtime": runtime, "goal_status": goal, "delivered": sent,
        "pending_events": len(selected) if not sent else 0, "last_sent": cursor["last_sent"], "error": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=QUEUE)
    parser.add_argument("--socket", type=Path, default=SOCKET)
    parser.add_argument("--thread-id", required=True)
    parser.add_argument("--poll", type=float, default=10)
    parser.add_argument("--cooldown", type=float, default=60)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--check", action="store_true", help="Read-only target check; sends no assistant turn input")
    args = parser.parse_args()
    if args.poll <= 0 or args.cooldown < 0:
        parser.error("Polling must be positive and cooldown nonnegative")
    args.queue.mkdir(parents=True, exist_ok=True)
    with (args.queue / "notify.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                tick(args.queue, args.thread_id, args.socket, args.cooldown, check=args.check)
            except Exception as error:
                (args.queue / "GOAL_INACTIVE").write_text("goal-unverified\n")
                write(args.queue / "notify-status.json", {"utc": datetime.now(timezone.utc).isoformat(),
                    "thread_id": args.thread_id, "error": f"{type(error).__name__}: {error}"})
                if args.check:
                    raise
            if args.once or args.check:
                break
            time.sleep(args.poll)


if __name__ == "__main__":
    main()
