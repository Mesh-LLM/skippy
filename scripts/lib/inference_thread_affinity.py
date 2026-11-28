"""Identify and temporarily bind only the owned server's hot scheduler thread."""

import os
from pathlib import Path


def snapshot(pid):
    result = {}
    for directory in (Path("/proc") / str(pid) / "task").iterdir():
        try:
            fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
            sched = (directory / "schedstat").read_text().split()
            migration = next((line.partition(":")[2].strip() for line in
                              (directory / "sched").read_text().splitlines()
                              if line.strip().startswith("se.nr_migrations")), None)
            tid = int(directory.name)
            result[tid] = {"comm": (directory / "comm").read_text().strip(),
                           "cpu_ticks": int(fields[11]) + int(fields[12]),
                           "start_ticks": int(fields[19]), "last_cpu": int(fields[36]),
                           "runtime_ns": int(sched[0]), "runqueue_ns": int(sched[1]),
                           "timeslices": int(sched[2]), "migrations": int(migration) if migration else None,
                           "affinity": sorted(os.sched_getaffinity(tid))}
        except FileNotFoundError:
            continue  # A non-target helper may exit while procfs is read.
    if pid not in result:
        raise ValueError("owned server process disappeared during affinity diagnostic")
    return result


def identify(windows):
    winners = []
    for before, after in windows:
        candidates = []
        for tid, row in after.items():
            old = before.get(tid)
            if (old and row["comm"] == "skippy-iteratio" and row["start_ticks"] == old["start_ticks"]):
                candidates.append((row["cpu_ticks"] - old["cpu_ticks"], tid))
        candidates.sort(reverse=True)
        if (not candidates or candidates[0][0] < max(1, os.sysconf("SC_CLK_TCK") // 20)
                or len(candidates) > 1 and candidates[0][0] <= 2 * candidates[1][0]):
            raise ValueError("warmup CPU deltas do not uniquely identify the scheduler")
        winners.append(candidates[0][1])
    if len(winners) != 2 or len(set(winners)) != 1:
        raise ValueError("scheduler identity differs across the two identification warmups")
    return winners[0]


class Affinity:
    def __init__(self, pid, tid, cpu):
        self.pid, self.tid, self.cpu = pid, tid, cpu
        self.initial = snapshot(pid)
        self.target = self.initial[tid]
        self.original = set(self.target["affinity"])
        if cpu not in self.original or len(self.original) <= 1:
            raise ValueError("diagnostic needs CPU9 available and a genuine stock affinity contrast")
        self.condition = "stock"

    def checked(self):
        current = snapshot(self.pid)
        target = current.get(self.tid)
        if not target or target["start_ticks"] != self.target["start_ticks"]:
            raise ValueError("scheduler TID disappeared or was reused")
        for tid, row in current.items():
            if tid == self.tid:
                expected = self.original if self.condition == "stock" else {self.cpu}
            elif tid in self.initial:
                expected = set(self.initial[tid]["affinity"])
            else:
                expected = self.original
            if set(row["affinity"]) != expected:
                raise ValueError("another thread inherited or changed affinity; diagnostic confounded")
        if sum(r["comm"] == "skippy-iteratio" for r in current.values()) != sum(
                r["comm"] == "skippy-iteratio" for r in self.initial.values()):
            raise ValueError("native iteration worker-pool count changed during affinity diagnostic")
        return current

    def switch(self, condition):
        if condition not in {"stock", "pinned"}:
            raise ValueError("unknown affinity diagnostic condition")
        before = self.checked()
        mask = self.original if condition == "stock" else {self.cpu}
        os.sched_setaffinity(self.tid, mask)
        self.condition = condition
        after = self.checked()
        return {"condition": condition, "before": before, "after": after}

    def restore(self):
        current = snapshot(self.pid)
        target = current.get(self.tid)
        if not target or target["start_ticks"] != self.target["start_ticks"]:
            raise ValueError("cannot verify scheduler identity for affinity restoration")
        # Restore any newly created threads that inherited the experimental
        # mask before failing the diagnostic; all belong to this owned server.
        for tid, row in current.items():
            if tid not in self.initial and set(row["affinity"]) == {self.cpu}:
                os.sched_setaffinity(tid, self.original)
        os.sched_setaffinity(self.tid, self.original)
        self.condition = "stock"
        return self.checked()
