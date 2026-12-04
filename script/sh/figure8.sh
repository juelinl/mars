#!/bin/bash
# Figure 8 (Section 7.8): scaling and latency (plans/figure8.tsv), one panel per part:
#   drives  all-SSD MARS (48 x 1) at each corpus's Recall@100 0.99 setting with the index striped over the first 1-6
#           drives (mars/index.sh --drives N builds the 1- to 5-drive copies from the final index's configuration).
#           Protocol as the paper's run: REPS repeats; in each, the drive counts in rotated order, each
#           copy's files rewritten before its process. Median throughput over the repeats, relative to one drive.
#   load    all-SSD MARS at the 0.95 setting: the closed loop (48 queries always in flight, "full" load) and the open
#           loop at 50% and 80% of the closed loop's median throughput (Poisson arrivals, 20 s of warm-up arrivals, a
#           60 s measurement window, at most 60 s of drain); p99 latency from arrival (waiting for a free lane
#           included). Protocol as the paper's runs: REPS repeats of each, the
#           index's files rewritten before every process; the open loop's schedule seeded by the repeat (1, 2, 3).
#           OFFERED_<load>=R fixes a load's rate instead (e.g. the paper's).
#   cores   one query at a time with every tier in DRAM, on 1-32 threads, each on its own physical core (search.sh
#           option single<T>), over the first 2,000 queries; REPS_CORES (2) repeats; the mean per-query time, averaged
#           over the repeats.
# PARTS (default "drives load cores") picks the panels; the drive panel needs DRIVES with six drives (or as many as it
# lists: the counts above it are skipped) and about 5 x 150 GB per corpus for the copies.
#   script/run.sh figure8 [--dataset ...] [--reps N] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/figure8}; REPS=${REPS:-3}; REPS_CORES=${REPS_CORES:-2}; SYSTEMS=${SYSTEMS:-mars}
PARTS=${PARTS:-"drives load cores"}
[[ " $SYSTEMS " == *" mars "* ]] || exit 0
P=$REPO/script/plans/figure8.tsv
ndrives=$(echo $DRIVES | wc -w | tr -d " ")
# offered_rate DIR LOAD DATASET: LOAD% of the closed loop's median throughput in DIR. A dry run has no closed loop and
# uses the closed-loop all-SSD throughput behind the paper's load measurements instead: run inputs (the open loop's rates
# in the printed commands), so they stay here rather than in script/reference/.
offered_rate() {
    python3 - "$1" "$2" "${DRY_RUN:-0}" "$3" <<'PY'
import csv, glob, statistics, sys
out, load, dry, d = sys.argv[1], float(sys.argv[2]) / 100, sys.argv[3] == "1", sys.argv[4]
q = [float(r["qps"]) for f in glob.glob(f"{out}/load-100-r[0-9]*.sum.tsv") for r in csv.DictReader(open(f), delimiter="\t")]
if not q:
    if not dry:
        sys.exit("no closed-loop throughput")
    q = [{"lotte": 1549.2, "hotpot": 675.2, "msmarco": 1899.4}[d]]  # the closed loop behind the paper's load panel
print(max(1, int(load * statistics.median(q) + 0.5)))
PY
}
for d in $DATASETS; do
    mkdir -p "$OUT/$d/plans"
    # cells: "part config n" per line; plans/<part>-<n>.plan holds its setting (configs repeat across parts)
    cells=$(awk -F'\t' -v d="$d" -v dir="$OUT/$d/plans" '!/^#/ && $1 == d {
        print $5 > (dir "/" $2 "-" $4 ".plan"); print $2, $3, $4 }' "$P")
    if [[ " $PARTS " == *" drives "* ]]; then
        counts=$(echo "$cells" | awk -v m="$ndrives" '$1 == "drives" && $3 < m { print $3 }' | sort -un)
        for n in $counts; do
            if [ "${DRY_RUN:-0}" = 1 ]; then echo "# mars/index.sh $d --drives $n"
            else bash "$REPO/mars/index.sh" "$d" --drives "$n"; fi
        done
        for rep in $(seq 1 "$REPS"); do
            for n in $(rotate $((rep - 1)) $ndrives $counts); do
                cn=$n; [ "$n" = "$ndrives" ] && cn=6  # all of DRIVES stands for the paper's six
                cfg=$(echo "$cells" | awk -v n="$cn" '$1 == "drives" && $3 == n { print $2 }')
                [ -n "$cfg" ] || continue
                o=$OUT/$d/drives-$cn-r$rep
                finished "$o" && continue
                names="mars-$d-planes"; [ "$n" = "$ndrives" ] || names="mars-$d-planes-d$n"
                refresh $names
                measure "$o" "$d" mars "$cfg" "$OUT/$d/plans/drives-$cn.plan"
            done
        done
    fi
    if [[ " $PARTS " == *" load "* ]] && echo "$cells" | grep -q "^load "; then
        for rep in $(seq 1 "$REPS"); do  # the closed loop: 48 queries always in flight
            finished "$OUT/$d/load-100-r$rep" && continue
            refresh "mars-$d-planes"
            measure "$OUT/$d/load-100-r$rep" "$d" mars ssd "$OUT/$d/plans/load-100.plan"
        done
        for L in $(echo "$cells" | awk '$1 == "load" && $3 < 100 { print $3 }'); do
            # the offered rate: L% of the closed loop's median throughput (the paper's rate in a dry run)
            var=OFFERED_$L; rate=${!var:-}; [ -n "$rate" ] || rate=$(offered_rate "$OUT/$d" "$L" "$d")
            log "figure8 $d: open loop at $L% = $rate queries/s"
            echo "$rate" > "$OUT/$d/load-$L.offered"
            for rep in $(seq 1 "$REPS"); do
                finished "$OUT/$d/load-$L-r$rep" && continue
                refresh "mars-$d-planes"
                measure "$OUT/$d/load-$L-r$rep" "$d" mars "ssd+open$rate+seed$rep" "$OUT/$d/plans/load-$L.plan"
            done
        done
    fi
    if [[ " $PARTS " == *" cores "* ]]; then
        for rep in $(seq 1 "$REPS_CORES"); do
            while read -r part cfg cn; do
                [ "$part" = cores ] || continue
                NQ=${NQ:-2000} measure "$OUT/$d/cores-$cn-r$rep" "$d" mars "$cfg" "$OUT/$d/plans/cores-$cn.plan"
            done <<< "$cells"
        done
    fi
done
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/figure8.py" "$OUT"
