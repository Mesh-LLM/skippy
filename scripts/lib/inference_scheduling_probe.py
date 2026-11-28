"""Numeric, bounded scheduling-probe export; never expose profiler metadata."""

import sqlite3


def summarize(path, probe):
    expected = {probe["main_tid"], probe["worker_tid"]}
    pid = probe["pid"]
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"SCHED_EVENTS", "OSRT_API", "StringIds"} <= names:
            raise ValueError("usable per-TID scheduling/OS runtime data unavailable; scheduling NOT RUN")
        columns = {r[1] for r in db.execute('PRAGMA table_info("SCHED_EVENTS")')}
        if not {"start", "globalTid", "cpu", "isSchedIn"} <= columns:
            raise ValueError("unsupported scheduling schema; scheduling NOT RUN")
        count = db.execute("SELECT count(*) FROM SCHED_EVENTS").fetchone()[0]
        if count > 100_000:
            raise ValueError("scheduling preflight exceeds bounded complete export")
        rows = []
        for start, global_tid, cpu, inside in db.execute(
                "SELECT start,globalTid,cpu,isSchedIn FROM SCHED_EVENTS ORDER BY start"):
            # Nsight serialized identifiers: PID bits24..47, TID bits0..23.
            tid = global_tid % 0x1000000
            if global_tid // 0x1000000 % 0x1000000 == pid and tid in expected:
                rows.append({"start": start, "tid": tid, "cpu": cpu, "isSchedIn": inside})
        for tid in expected:
            events = [r for r in rows if r["tid"] == tid]
            if (len(events) < 4 or {r["isSchedIn"] for r in events} != {0, 1}
                    or any(a["start"] >= b["start"] or a["isSchedIn"] == b["isSchedIn"]
                           for a, b in zip(events, events[1:]))):
                raise ValueError("missing, lost or ambiguous scheduling transitions for known probe TID")
        apis = db.execute("SELECT a.start,a.end,a.globalTid FROM OSRT_API a "
                          "JOIN StringIds s ON a.nameId=s.id WHERE s.value='usleep' ORDER BY a.start").fetchall()
        apis = [(a, b) for a, b, tid in apis if tid // 0x1000000 % 0x1000000 == pid
                and tid % 0x1000000 == probe["main_tid"]]
        markers = probe["markers"]
        if len(apis) != len(markers) or len(markers) != 32:
            raise ValueError("probe clock markers missing/ambiguous; no application-clock join")
        lower, upper = [], []
        for (start, end), marker in zip(apis, markers):
            lower.append(marker["before_ns"] - start)
            upper.append(marker["after_ns"] - end)
            # Every known sleep must have a recorded switch-out and switch-in.
            sleep_events = [r for r in rows if r["tid"] == probe["main_tid"]
                            and start <= r["start"] <= end]
            if not {0, 1} <= {r["isSchedIn"] for r in sleep_events}:
                raise ValueError("known sleep lacks scheduling boundaries; incomplete capture")
        lo, hi = max(lower), min(upper)
        if not 0 <= hi - lo <= 20_000:
            raise ValueError("same-host clock alignment wider than20us or inconsistent")
    return {"status": "preflight-capable", "scope": "Synthetic two-thread scheduling capability only",
            "pid": pid, "main_tid": probe["main_tid"], "worker_tid": probe["worker_tid"],
            "sched_events": rows, "clock_offset_ns": [lo, hi], "clock_uncertainty_ns": hi - lo,
            "complete_sleep_markers": len(markers), "raw_profiles_uploaded": False,
            "limitations": ["Synthetic TIDs are not the actual serving receiver identities",
                            "Context switches do not by themselves separate blocked from runnable delay",
                            "Known sleeps and alternating transitions audit probe coverage, not all possible event loss",
                            "Real workload still needs exact receiver identity and request-clock alignment",
                            "No GPU/model qualification or performance verdict"]}
