"""Simulate Hadoop-style MapReduce job logs with injected infrastructure faults.

Labels: NORMAL, DISK_FULL, MACHINE_DOWN, NETWORK_DISCONNECTION.

Each fault case is assigned an observability level:
  explicit   - at least one direct, cause-specific message is logged
  ambiguous  - only symptoms shared with other causes (timeouts, resets, task failures)
  none       - the fault leaves no trace in the application log (tasks silently rescheduled)

Confounders deliberately included in NORMAL jobs: transient connection retries,
single task-attempt timeouts, benign disk-usage warnings, and application errors
that fail the job without any infrastructure fault.

Two wording sets exist. Set "A" is used for train/validation/test. Set "B" contains
paraphrased messages and is used only for the robustness test, to check whether
rules and the classifier break when error wording changes.
"""
import json
import os
import random
import sys
from datetime import datetime, timedelta

LABELS = ["NORMAL", "DISK_FULL", "MACHINE_DOWN", "NETWORK_DISCONNECTION"]
OBS_P = {"explicit": 0.55, "ambiguous": 0.30, "none": 0.15}

# Cause-specific (explicit) messages, by wording set.
EXPLICIT = {
    "A": {
        "DISK_FULL": [
            "java.io.IOException: No space left on device",
            "org.apache.hadoop.util.DiskChecker$DiskErrorException: Could not find any valid local directory for output/{att}/file.out",
            "org.apache.hadoop.fs.FSError: java.io.IOException: No space left on device",
        ],
        "MACHINE_DOWN": [
            "Node {host}:45454 lost: no heartbeat received for 600000 ms",
            "Container {cont} released on a *lost* node {host}",
            "Deactivating Node {host}:45454 as it is now LOST",
        ],
        "NETWORK_DISCONNECTION": [
            "java.net.NoRouteToHostException: No route to host from {src} to {host}:13562",
            "java.net.SocketException: Network is unreachable (connect failed) to {host}",
            "java.net.UnknownHostException: {host}: Name or service not known",
        ],
    },
    "B": {
        "DISK_FULL": [
            "write failed: ENOSPC (device has no free blocks) while spilling {att}",
            "local storage exhausted on {host}; all configured local dirs are full",
        ],
        "MACHINE_DOWN": [
            "NodeManager on {host} declared dead after heartbeat timeout",
            "host {host} stopped responding to the ResourceManager; marking unhealthy and reclaiming containers",
        ],
        "NETWORK_DISCONNECTION": [
            "connect to {host}:13562 failed: host is unreachable from {src}",
            "routing failure between {src} and {host}; packets dropped",
        ],
    },
}

# Symptoms shared across causes (ambiguous evidence).
SYMPTOMS = {
    "A": [
        "java.net.SocketTimeoutException: 60000 millis timeout while waiting for channel to be ready for read. remote={host}:50010",
        "java.io.IOException: Connection reset by peer (remote {host})",
        "java.net.ConnectException: Connection refused to {host}:13562",
        "Diagnostics report from {att}: Container killed by the ApplicationMaster. Exit code 143",
        "Task {att} failed: Timed out after 600 secs",
    ],
    "B": [
        "read from {host}:50010 stalled for 60s; giving up",
        "peer {host} closed the stream unexpectedly",
        "{host}:13562 refused the connection",
        "attempt {att} terminated by AM (exit 143)",
        "attempt {att} made no progress for 600s and was failed",
    ],
}

SHUFFLE_FAIL = {
    "A": "Failed to fetch map output for {att} from {host}:13562; reporting fetch failure",
    "B": "shuffle copy of {att} output from {host} failed; will report",
}
SPILL_FAIL = {
    "A": "Error while doing final merge for {att}: java.io.IOException: Spill failed",
    "B": "final merge for {att} aborted: spill to local disk did not complete",
}

BENIGN = [
    "Retrying connect to server: {host}/10.190.173.{n}:8030. Already tried 0 time(s); retry policy is RetryUpToMaximumCountWithFixedSleep",
    "Detected pause in JVM or host machine (eg GC): pause of approximately 1504ms",
    "Slow ReadProcessor read fields took 31026ms (threshold=30000ms); ack: seqno: 77 status: SUCCESS",
    "Speculative attempt {att} killed: original attempt finished first",
    "DiskChecker: directory /hadoop/yarn/local usage at 91%, above warning threshold of 90%",
    "Connection refused to {host}:13562, retrying in 1000 ms",
]
APP_ERRORS = [
    "java.lang.NullPointerException at com.example.etl.ParseMapper.map(ParseMapper.java:58)",
    "java.lang.NumberFormatException: For input string: \"N/A\" at com.example.etl.ParseMapper.map(ParseMapper.java:71)",
    "java.lang.OutOfMemoryError: Java heap space at com.example.agg.JoinReducer.reduce(JoinReducer.java:112)",
]


class Job:
    def __init__(self, rng, idx, label, wording, extra_noise):
        self.rng, self.idx, self.label = rng, idx, label
        self.wording, self.extra_noise = wording, extra_noise
        self.ts = datetime(2015, 10, 18, 18, 0, 0) + timedelta(minutes=rng.randint(0, 50000))
        self.app = f"application_14451{rng.randint(10000000, 99999999)}_{rng.randint(1, 60):04d}"
        self.hosts = [f"MININT-{rng.choice('ABCDEFGH')}{rng.randint(100, 999)}" for _ in range(rng.randint(4, 8))]
        self.hosts = list(dict.fromkeys(self.hosts))
        self.lines, self.attempts = [], []
        self.obs = "n/a" if label == "NORMAL" else self._pick_obs()

    def _pick_obs(self):
        r, acc = self.rng.random(), 0.0
        for k, p in OBS_P.items():
            acc += p
            if r < acc:
                return k
        return "none"

    def log(self, level, comp, msg):
        self.ts += timedelta(milliseconds=self.rng.randint(5, 4000))
        self.lines.append(f"{self.ts:%Y-%m-%d %H:%M:%S},{self.rng.randint(0, 999):03d} {level} [{comp}] {msg}")

    def att(self, kind="m"):
        a = f"attempt_{self.app[12:]}_{kind}_{self.rng.randint(0, 40):06d}_{self.rng.randint(0, 2)}"
        self.attempts.append(a)
        return a

    def fill(self, tmpl, host=None):
        r = self.rng
        return tmpl.format(host=host or r.choice(self.hosts), src=r.choice(self.hosts), att=self.att(),
                           cont=f"container_{self.app[12:]}_01_{r.randint(2, 99):06d}", n=r.randint(2, 250))

    def benign(self, k):
        for _ in range(k):
            self.log(self.rng.choice(["INFO", "WARN"]), "main", self.fill(self.rng.choice(BENIGN)))


def build(job):
    r, w = job.rng, job.wording
    nmaps, nred = r.randint(6, 24), r.randint(1, 4)
    job.log("INFO", "main", f"org.apache.hadoop.mapreduce.v2.app.MRAppMaster: Created MRAppMaster for application {job.app}")
    job.log("INFO", "main", f"Job {job.app.replace('application', 'job')} initialized: {nmaps} maps, {nred} reduces")
    noise_k = r.randint(1, 4) * (4 if job.extra_noise else 1)
    fault_host = r.choice(job.hosts)
    fault_at = r.randint(nmaps // 3, nmaps)

    for i in range(nmaps + nred):
        kind = "m" if i < nmaps else "r"
        host = r.choice(job.hosts)
        a = job.att(kind)
        job.log("INFO", "RMCommunicator Allocator", f"Assigned container to {a} on host {host}")
        if r.random() < 0.25:
            job.benign(1)
        if i == fault_at and job.label != "NORMAL":
            inject(job, fault_host)
        # Tasks on the faulty host after the fault fail and get rescheduled.
        if job.label != "NORMAL" and i > fault_at and host == fault_host and job.obs != "none" and r.random() < 0.6:
            job.log("WARN", "AsyncDispatcher", f"{a} transitioned from RUNNING to FAILED on {host}")
            host = r.choice([h for h in job.hosts if h != fault_host] or job.hosts)
            job.log("INFO", "RMCommunicator Allocator", f"Rescheduled {a} on host {host}")
        # Routine progress chatter: most of a real application log.
        for p in sorted(r.sample(range(1, 100), r.randint(4, 10))):
            job.log("INFO", "IPC Server handler 7 on 62270", f"Progress of TaskAttempt {a} is : {p / 100:.7f}")
        if r.random() < 0.5:
            job.log("INFO", "RMCommunicator Allocator",
                    f"Recalculating schedule, headroom=<memory:{r.randint(1, 40) * 1024}, vCores:{r.randint(1, 8)}>")
        job.log("INFO", "AsyncDispatcher", f"{a} TaskAttempt Transitioned from RUNNING to SUCCEEDED")
        job.log("INFO", "AsyncDispatcher", f"Num completed Tasks: {i + 1}")
    job.benign(noise_k)

    # Confounders in normal jobs.
    status = "SUCCEEDED"
    if job.label == "NORMAL":
        if r.random() < 0.35:  # transient symptom that recovers
            job.log("WARN", "main", job.fill(r.choice(SYMPTOMS[w])))
            job.log("INFO", "main", "Retry succeeded; task attempt continued")
        if r.random() < 0.12:  # application bug fails the job, no infra fault
            job.log("ERROR", "YarnChild", r.choice(APP_ERRORS))
            status = "FAILED"
    else:
        # Faults fail the job sometimes; Hadoop often recovers by rescheduling.
        if job.obs != "none" and r.random() < 0.4:
            status = "FAILED"
    job.log("INFO", "main", f"Job {job.app.replace('application', 'job')} completed with state {status}")
    return job


def inject(job, host):
    r, w, lab, obs = job.rng, job.wording, job.label, job.obs
    if obs == "none":
        return
    if obs == "explicit":
        for _ in range(r.randint(1, 3)):
            job.log("ERROR", "main", job.fill(r.choice(EXPLICIT[w][lab]), host))
    # Symptoms appear for both explicit and ambiguous cases.
    hosts = [host] if lab != "NETWORK_DISCONNECTION" else r.sample(job.hosts, k=min(len(job.hosts), r.randint(2, 4)))
    for _ in range(r.randint(2, 5)):
        job.log("WARN", "main", job.fill(r.choice(SYMPTOMS[w]), r.choice(hosts)))
    if lab == "NETWORK_DISCONNECTION" and r.random() < 0.7:
        for _ in range(r.randint(1, 3)):
            job.log("WARN", "Fetcher", job.fill(SHUFFLE_FAIL[w], r.choice(hosts)))
    if lab == "DISK_FULL" and r.random() < 0.6:
        job.log("ERROR", "main", job.fill(SPILL_FAIL[w], host))
    if lab == "MACHINE_DOWN" and r.random() < 0.5:
        job.log("WARN", "main", job.fill(SHUFFLE_FAIL[w], host))  # deliberate overlap with network


def make_split(name, n_per_class, seed, wording="A", extra_noise=False):
    rng = random.Random(seed)
    rows = []
    for li, lab in enumerate(LABELS):
        for k in range(n_per_class):
            j = build(Job(rng, len(rows), lab, wording, extra_noise))
            rows.append({"id": f"{name}-{len(rows):04d}", "split": name, "label": lab,
                         "observability": j.obs, "wording": wording, "extra_noise": extra_noise,
                         "lines": j.lines})
    rng.shuffle(rows)
    return rows


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    splits = {
        "train": make_split("train", 200, 1),
        "val": make_split("val", 100, 2),
        "test": make_split("test", 200, 3),
        "test_wording": make_split("test_wording", 100, 4, wording="B"),
        "test_noisy": make_split("test_noisy", 100, 5, extra_noise=True),
    }
    for name, rows in splits.items():
        with open(f"{out}/{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        n_lines = sum(len(r["lines"]) for r in rows) / len(rows)
        print(f"{name}: {len(rows)} jobs, mean {n_lines:.0f} lines")
