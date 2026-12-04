#!/usr/bin/env python3
# Copied unchanged from baseline/common memrun.py (a03e3f1), so MARS and the baselines measure memory the same way.
# memrun.py NAME OUT.json -- CMD...: run CMD, sample its process tree every second, record peak memory.
# rss_*: sums of RssAnon / RssFile(+RssShmem) over the processes (fields anon_gib / file_gib / total_gib, as before):
#   pages shared between processes (copy-on-write after fork, a shared page cache mapping) count once PER process.
# pss_*: proportional set size (/proc/PID/smaps_rollup Pss_Anon / Pss_File + Pss_Shmem): a shared page is split
#   between the processes mapping it, so the sum is the tree's real footprint. Use pss_total_gib for E2.
# MEMRUN_INTERVAL_S (default 1, as copied): the sampling interval, e.g. 0.2 for runs of a few seconds (all-SSD runs),
#   whose peak a 1 s sampler can miss; the only change from the copy.
import json, os, subprocess, sys, time
name, out, cmd = sys.argv[1], sys.argv[2], sys.argv[4:]
def tree(pid):
    kids = [pid]
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            for c in open(f"/proc/{pid}/task/{t}/children").read().split(): kids += tree(int(c))
    except OSError: pass
    return kids
def fields(path, keys):
    d = {}
    try:
        for l in open(path):
            k, _, v = l.partition(":")
            if k in keys: d[k] = int(v.split()[0])
    except (OSError, ValueError): pass
    return d
RSS = ("RssAnon", "RssFile", "RssShmem"); PSS = ("Pss_Anon", "Pss_File", "Pss_Shmem")
t0 = time.time(); p = subprocess.Popen(cmd, stdout=open(out + ".stdout", "w"), stderr=open(out + ".stderr", "w"))
peak = dict.fromkeys(("anon_gib", "file_gib", "total_gib", "pss_anon_gib", "pss_file_gib", "pss_total_gib", "processes"), 0)
while p.poll() is None:
    a = f = pa = pf = 0; procs = tree(p.pid)
    for q in procs:
        m = fields(f"/proc/{q}/status", RSS); a += m.get("RssAnon", 0); f += m.get("RssFile", 0) + m.get("RssShmem", 0)
        s = fields(f"/proc/{q}/smaps_rollup", PSS); pa += s.get("Pss_Anon", 0); pf += s.get("Pss_File", 0) + s.get("Pss_Shmem", 0)
    for k, v in (("anon_gib", a), ("file_gib", f), ("total_gib", a + f), ("pss_anon_gib", pa), ("pss_file_gib", pf),
                 ("pss_total_gib", pa + pf)):
        peak[k] = max(peak[k], v / 2**20)
    peak["processes"] = max(peak["processes"], len(procs))
    time.sleep(float(os.environ.get("MEMRUN_INTERVAL_S", "1")))
r = {"run": name, "exit": p.returncode, "seconds": round(time.time() - t0, 1),
     **{k: (round(v, 2) if k != "processes" else v) for k, v in peak.items()}}
json.dump(r, open(out, "w")); print(json.dumps(r), flush=True)
