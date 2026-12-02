"""Layered incident-diagnosis pipeline.

Layer 1  parse        log lines -> typed events + structured job summary
Layer 2  rules        explicit, cause-specific evidence -> label (high confidence)
Layer 3  classifier   calibrated model over structured + text features
Layer 4  abstain      if classifier confidence < threshold, defer (to an LLM or to a human)
"""
import re
from collections import Counter

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

LABELS = ["NORMAL", "DISK_FULL", "MACHINE_DOWN", "NETWORK_DISCONNECTION"]

# ---------------------------------------------------------------- Layer 1: parse
# Patterns are written from well-known Hadoop/Java error messages (wording set A).
EVENT_PATTERNS = {
    "disk_explicit": r"No space left on device|DiskErrorException|Could not find any valid local directory",
    "node_lost_explicit": r"no heartbeat received|released on a \*lost\* node|is now LOST",
    "net_explicit": r"NoRouteToHostException|Network is unreachable|UnknownHostException",
    "timeout": r"SocketTimeoutException|Timed out after",
    "reset": r"Connection reset by peer",
    "refused": r"Connection refused",
    "killed": r"Container killed|Exit code 143",
    "fetch_fail": r"Failed to fetch map output",
    "spill_fail": r"Spill failed|final merge",
    "task_failed": r"from RUNNING to FAILED",
    "rescheduled": r"Rescheduled attempt",
    "disk_warn": r"usage at \d+%",
    "app_error": r"NullPointerException|NumberFormatException|OutOfMemoryError",
    "retry_ok": r"Retry succeeded|retrying in \d+ ms|Already tried \d+ time",
}
EVENT_RE = {k: re.compile(v) for k, v in EVENT_PATTERNS.items()}
HOST_RE = re.compile(r"MININT-[A-H]\d{3}")
LEVEL_RE = re.compile(r"^\S+ \S+ (INFO|WARN|ERROR) ")
ID_RE = re.compile(r"(attempt|container|application|job)_[\d_mr]+|MININT-[A-H]\d{3}|\d+")


def level(line):
    m = LEVEL_RE.match(line)
    return m.group(1) if m else "INFO"


def template(line):
    """Strip timestamp and identifiers so repeated messages collapse to one template."""
    body = line.split("] ", 1)[-1]
    return ID_RE.sub("<*>", body)


def parse(lines):
    events = Counter()
    err_hosts = Counter()
    status = "UNKNOWN"
    for ln in lines:
        lv = level(ln)
        for k, rx in EVENT_RE.items():
            if rx.search(ln):
                events[k] += 1
        if lv in ("WARN", "ERROR") and not EVENT_RE["retry_ok"].search(ln):
            for h in set(HOST_RE.findall(ln)):
                err_hosts[h] += 1
        if "completed with state" in ln:
            status = ln.rsplit(" ", 1)[-1]
    n_err = sum(err_hosts.values())
    return {
        "events": dict(events),
        "status": status,
        "n_warn": sum(level(l) == "WARN" for l in lines),
        "n_error": sum(level(l) == "ERROR" for l in lines),
        "n_err_hosts": len(err_hosts),
        "top_host_share": (max(err_hosts.values()) / n_err) if n_err else 0.0,
        "err_hosts": dict(err_hosts),
    }


def warn_error_text(lines):
    return "\n".join(template(l) for l in lines if level(l) in ("WARN", "ERROR"))


# ---------------------------------------------------------------- Layer 2: rules
EXPLICIT_FAMILY = {"disk_explicit": "DISK_FULL", "node_lost_explicit": "MACHINE_DOWN",
                   "net_explicit": "NETWORK_DISCONNECTION"}


def rule(summary):
    """Return a label only when exactly one explicit evidence family is present."""
    fams = {lab for ev, lab in EXPLICIT_FAMILY.items() if summary["events"].get(ev)}
    return fams.pop() if len(fams) == 1 else None


# ---------------------------------------------------------------- Layer 3: classifier
STRUCT_KEYS = list(EVENT_PATTERNS)


def struct_vector(s):
    v = [np.log1p(s["events"].get(k, 0)) for k in STRUCT_KEYS]
    v += [float(s["status"] == "FAILED"), np.log1p(s["n_warn"]), np.log1p(s["n_error"]),
          float(s["n_err_hosts"]), s["top_host_share"], float(s["n_err_hosts"] >= 2)]
    return v


class Classifier:
    def __init__(self):
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                     token_pattern=r"[A-Za-z][A-Za-z$.]+")
        self.model = None

    def _X(self, summaries, texts, fit=False):
        T = self.tfidf.fit_transform(texts) if fit else self.tfidf.transform(texts)
        S = csr_matrix(np.array([struct_vector(s) for s in summaries]))
        return hstack([S, T]).tocsr()

    def fit(self, summaries, texts, y, cal_summaries, cal_texts, cal_y):
        X = self._X(summaries, texts, fit=True)
        base = LogisticRegression(max_iter=3000, C=2.0)
        base.fit(X, y)
        # Calibrate on held-out validation data so probabilities mean what they say.
        self.model = CalibratedClassifierCV(base, method="sigmoid", cv="prefit") \
            if _supports_prefit() else _calibrate_frozen(base)
        self.model.fit(self._X(cal_summaries, cal_texts), cal_y)
        return self

    def predict_proba(self, summaries, texts):
        P = self.model.predict_proba(self._X(summaries, texts))
        order = [list(self.model.classes_).index(l) for l in LABELS]
        return P[:, order]


def _supports_prefit():
    import sklearn
    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    return (major, minor) < (1, 6)


def _calibrate_frozen(base):
    from sklearn.frozen import FrozenEstimator
    return CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")


# ---------------------------------------------------------------- Layer 4: decide
class NoveltyGate:
    """Flags WARN/ERROR messages whose template never appeared in training data.

    A classifier trained on known messages can be confidently wrong on new wording,
    so an unseen error message is a reason to defer rather than to guess.
    """
    def __init__(self, train_line_lists):
        self.known = {template(l) for lines in train_line_lists for l in lines if level(l) in ("WARN", "ERROR")}

    def novel(self, lines):
        return sum(1 for l in lines if level(l) in ("WARN", "ERROR") and template(l) not in self.known)


def decide(summary, proba, tau, use_rules=True, n_novel=0):
    """Return (prediction, source). prediction is a label or 'DEFER'."""
    if use_rules:
        r = rule(summary)
        if r:
            return r, "rule"
    if n_novel > 0:
        return "DEFER", "novel"
    i = int(np.argmax(proba))
    if proba[i] >= tau:
        return LABELS[i], "classifier"
    return "DEFER", "defer"
