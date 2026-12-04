# One TSV row per (run, setting): qps (last pass), latency p50/p95, recall, reads and MB per query, stage ms, and what
# the drives served during that pass (mars_search [DISK]: GB/s, read requests/s, 4 KiB pages/s, mean request KiB;
# '-' for runs without it).
# usage: paper_sum.py GT OUTFILE... (gt: qid doc rank)
import json, sys, collections, re, os
gt = collections.defaultdict(list)
for l in open(sys.argv[1]):
    p = l.split(); gt[int(p[0])].append((int(p[2]), int(p[1])))
gt = {q: [x for _, x in sorted(v)] for q, v in gt.items()}
ST = ("ivf_route", "ivf_scan", "merge", "doc_filter", "rerank")
DISK = ("gbps", "iops", "pages4k_per_s", "request_kib")
print("run\tsetting\tqps\tp50\tp95\tR@10\tR@100\treads\tMB\t" + "\t".join(ST) + "\tdisk_GBps\tdisk_IOPS\tdisk_pages4k_s\tdisk_req_KiB")
for f in sys.argv[2:]:
    runs, rows, cur, disk = [], collections.defaultdict(list), None, {}
    for l in open(f):
        if l.startswith("[RUN]"): runs.append(float(re.search(r" qps=([0-9.]+)", l).group(1)))
        elif l.startswith("[DISK]"):
            kv = dict(x.split("=", 1) for x in l.split()[1:])
            disk[(kv["setting"], int(kv["pass"]))] = kv
        elif l.startswith('{"query"'):
            r = json.loads(l)
            if not r.get("censored"):  # open loop: not run by the drain deadline (no results)
                rows[(r["config"], r["pass"])].append(r)
    last = max((p for _, p in rows), default=0)
    cfgs = list(dict.fromkeys(c for c, _ in rows))
    per = len(runs) // max(1, len(cfgs))
    for i, c in enumerate(cfgs):
        rs = rows[(c, last)]
        if not rs: continue
        qps = runs[i * per + per - 1] if per else 0
        lat = sorted(r["latency_ms"] if r.get("arrival_ms", 0) > 0 or any(x.get("arrival_ms", 0) > 0 for x in rs[:5]) else r["ms"] for r in rs)  # closed loop: the query's own time
        r10 = sum(len(set(r["ids"][:10]) & set(gt[r["query"]][:10])) / 10 for r in rs) / len(rs)
        r100 = sum(len(set(r["ids"][:100]) & set(gt[r["query"]][:100])) / 100 for r in rs) / len(rs)
        st = lambda k, s: sum(r["stages"].get(s, {}).get(k, 0) for r in rs) / len(rs)
        reads = sum(st("reads", s) for s in ST); mb = sum(st("bytes", s) for s in ST) / 1e6
        name = os.path.basename(f)[:-4]
        print(f"{name}\t{c}\t{qps:.1f}\t{lat[len(lat)//2]:.2f}\t{lat[int(len(lat)*.95)]:.2f}\t{r10:.4f}\t{r100:.4f}\t{reads:.0f}\t{mb:.1f}\t" +
              "\t".join(f"{st('ms', s):.2f}" for s in ST) + "\t" +
              "\t".join((f"{float(disk[(c, last)][k]):.2f}" if (c, last) in disk else "-") for k in DISK))
