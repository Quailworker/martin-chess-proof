"""Provenance ledger: an append-only, hash-chained record of what was trained/tuned, on which machine, from which inputs.

Every entry stores the SHA-256 of its input and output files, the machine fingerprint, the git commits of engine/ and
cpp/, and the hash of the previous entry. Changing or deleting any earlier entry breaks the chain, and `verify` reports it.

  python tools/prov.py machine                                   # print this machine's fingerprint
  python tools/prov.py run --label L --in A --out B -- CMD ...   # run CMD, log its output, record inputs/outputs/hardware
  python tools/prov.py snapshot --label L --note "..." FILE ...  # record the hashes of existing files
  python tools/prov.py verify                                    # check the chain and whether recorded files still match
  python tools/prov.py head                                      # hash of the latest entry (to timestamp externally)

Ledger: provenance/ledger.jsonl, run logs: provenance/logs/. Paths are stored relative to ~/Projects/chessbot.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import resource
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROV = ROOT / "provenance"
LEDGER = PROV / "ledger.jsonl"
LOGS = PROV / "logs"
GENESIS = "0" * 64


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def file_record(p):
    p = Path(p)
    if not p.is_absolute():
        p = ROOT / p
    if not p.is_file():
        return {"missing": True}
    st = p.stat()
    return {"sha256": sha256_file(p), "bytes": st.st_size,
            "mtime": dt.datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds")}


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def machine():
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    mem_kb = int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal")))
    mid = Path("/etc/machine-id").read_text().strip() if Path("/etc/machine-id").exists() else ""
    return {
        "hostname": platform.node(),
        "machine_id_sha256": hashlib.sha256(mid.encode()).hexdigest() if mid else None,
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "ram_gb": round(mem_kb / 1024 ** 2, 1),
        "gpu": sh(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]) or None,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }


def git_state(path):
    if not (path / ".git").exists():
        return None
    head = sh(["git", "-C", str(path), "rev-parse", "HEAD"])
    dirty = bool(sh(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"]))
    return {"commit": head, "dirty": dirty}


def read_ledger():
    if not LEDGER.exists():
        return []
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]


def entry_hash(e):
    body = {k: v for k, v in e.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def append(entry):
    PROV.mkdir(exist_ok=True)
    entries = read_ledger()
    now = dt.datetime.now().astimezone()
    full = {"seq": len(entries), "time": now.isoformat(timespec="seconds"),
            "time_utc": now.astimezone(dt.timezone.utc).isoformat(timespec="seconds"),
            "prev": entries[-1]["hash"] if entries else GENESIS, **entry,
            "machine": machine(), "git": {"engine": git_state(ROOT / "engine"), "cpp": git_state(ROOT / "cpp")}}
    full["hash"] = entry_hash(full)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(full, sort_keys=True) + "\n")
    if (PROV / ".git").exists():
        subprocess.run(["git", "-C", str(PROV), "add", "-A"], capture_output=True)
        subprocess.run(["git", "-C", str(PROV), "commit", "-q", "-m", f"#{full['seq']} {full['kind']}: {full['label']}",
                        "-m", f"entry hash {full['hash']}"], capture_output=True)
    print(f"ledger #{full['seq']} {full['kind']} '{full['label']}'  hash {full['hash']}")
    return full


def cmd_run(a):
    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log = LOGS / f"{stamp}_{a.label.replace('/', '_')}.log"
    inputs = {rel(p): file_record(p) for p in a.inputs}
    t0 = time.time()
    with open(log, "w") as lf:
        lf.write(f"# cmd: {shlex.join(a.cmd)}\n# cwd: {os.getcwd()}\n# start: {dt.datetime.now().astimezone().isoformat()}\n")
        lf.flush()
        p = subprocess.Popen(a.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            lf.write(line)
            lf.flush()
        rc = p.wait()
        lf.write(f"# end: {dt.datetime.now().astimezone().isoformat()}  exit {rc}\n")
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    append({"kind": "run", "label": a.label, "note": a.note, "cmd": a.cmd, "cwd": rel(os.getcwd()), "exit": rc,
            "wall_s": round(time.time() - t0, 1), "cpu_user_s": round(ru.ru_utime, 1), "cpu_sys_s": round(ru.ru_stime, 1),
            "max_rss_mb": round(ru.ru_maxrss / 1024, 1), "inputs": inputs,
            "outputs": {rel(p): file_record(p) for p in a.outputs}, "log": {rel(log): file_record(log)}})
    sys.exit(rc)


def cmd_snapshot(a):
    append({"kind": "snapshot", "label": a.label, "note": a.note, "files": {rel(p): file_record(p) for p in a.files}})


def cmd_note(a):
    append({"kind": "note", "label": a.label, "note": a.note})


def cmd_verify(a):
    entries, prev, ok = read_ledger(), GENESIS, True
    for e in entries:
        problems = []
        if e.get("prev") != prev:
            problems.append("chain broken (prev hash does not match the entry before)")
        if entry_hash(e) != e.get("hash"):
            problems.append("entry was edited after it was written (hash mismatch)")
        changed = []
        for group in ("inputs", "outputs", "files", "log"):
            for path, rec in (e.get(group) or {}).items():
                if rec.get("missing"):
                    continue
                now = file_record(path)
                if now.get("missing"):
                    changed.append(f"{path}: gone")
                elif now["sha256"] != rec["sha256"]:
                    changed.append(f"{path}: changed since")
        status = "OK" if not problems else "BROKEN: " + "; ".join(problems)
        ok &= not problems
        print(f"#{e['seq']:3d} {e['time']} {e['kind']:8s} {e['label']:32s} {status}")
        for c in changed if a.files else []:
            print(f"       note: {c}")
        prev = e["hash"]
    print(f"\n{len(entries)} entries, chain {'intact' if ok else 'BROKEN'}; head {prev}")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd_name", required=True)
    sub.add_parser("machine").set_defaults(fn=lambda a: print(json.dumps(machine(), indent=2)))
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--note", default="")
    r.add_argument("--in", dest="inputs", action="append", default=[])
    r.add_argument("--out", dest="outputs", action="append", default=[])
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("snapshot")
    s.add_argument("--label", required=True)
    s.add_argument("--note", default="")
    s.add_argument("files", nargs="+")
    s.set_defaults(fn=cmd_snapshot)
    n = sub.add_parser("note")
    n.add_argument("--label", required=True)
    n.add_argument("--note", required=True)
    n.set_defaults(fn=cmd_note)
    v = sub.add_parser("verify")
    v.add_argument("--files", action="store_true", help="also list recorded files that changed or disappeared since")
    v.set_defaults(fn=cmd_verify)
    sub.add_parser("head").set_defaults(fn=lambda a: print(read_ledger()[-1]["hash"] if read_ledger() else GENESIS))
    a = ap.parse_args()
    if a.cmd_name == "run":
        if a.cmd and a.cmd[0] == "--":
            a.cmd = a.cmd[1:]
        if not a.cmd:
            ap.error("run needs a command after --")
    a.fn(a)


if __name__ == "__main__":
    main()
