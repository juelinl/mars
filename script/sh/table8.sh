#!/bin/bash
# Table 8 and Section 7.10: index size and build cost. Per corpus, the paper's index configuration (mars/build.json)
# built from scratch from the raw embeddings with mars_build --onepass, striped over the drives in DRIVES, starting from
# a cold page cache, then its residuals split into the high and low planes (mars_bundle planes). Each step runs under GNU
# time (wall seconds and peak resident memory). The token assignment rereads the embeddings (onepass.assign_source
# reread), as the paper's measurement. The sizes come from the planes index's manifest; the built copies are deleted
# afterwards (KEEP=1 keeps them in $ROOT/tmp/table8).
# One build per corpus (the paper's numbers are single builds): about 3 / 3 / 6 minutes on the paper's machine.
# py/table8.py prints the table beside the paper's values. A build from scratch orders documents with a kNN graph
# built in parallel, so its document order (and the files laid out in it) can differ from the paper's index; sizes and
# times do not depend on it.
#   script/run.sh table8 [--dataset ...] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/table8}; SYSTEMS=${SYSTEMS:-mars}
[[ " $SYSTEMS " == *" mars "* ]] || exit 0
B=$ROOT/build/mars; T=$ROOT/tmp/table8; TIME=${TIME:-/usr/bin/time}
mkdir -p "$OUT"
[ "${DRY_RUN:-0}" = 1 ] || "$TIME" -f "%e %M" true 2> /dev/null || die "table8 needs GNU time ($TIME; e.g. apt install time)"
for d in $DATASETS; do
    [ -s "$OUT/$d.planes.time" ] && [ "${DRY_RUN:-0}" != 1 ] && { log "table8 $d: done earlier"; continue; }
    [ "${DRY_RUN:-0}" = 1 ] || fetch_raw "$d"
    R=$DATA/$d/raw b=$T/$d p=$T/$d-planes
    shards=() roots=()
    for x in $DRIVES; do shards+=("$x/mars-$d-scratch"); roots+=(--shard-root "$x/mars-$d-scratch-planes"); done
    build=(numactl --physcpubind="$CPUS" --membind="$MEMNODE" "$TIME" -f "%e %M" -o "$OUT/$d.build.time"
           "$B/mars_build" --onepass "$OUT/$d-scratch.json" "$b" ${shards[@]+"${shards[@]}"})
    planes=(numactl --physcpubind="$CPUS" --membind="$MEMNODE" "$TIME" -f "%e %M" -o "$OUT/$d.planes.time"
            "$B/mars_bundle" planes "$p" ${roots[@]+"${roots[@]}"} --stripe-unit 524288)
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "# $d"; printf '%q ' "${build[@]}"; echo; printf '%q ' "${planes[@]}"; echo; continue; fi
    python3 - "$REPO/mars/build.json" "$R" "$OUT/$d-scratch.json" "$NCPU" <<'PY' || die "$d: no build configuration"
import json, os, sys
conf, raw, out, threads = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
c = json.load(open(conf))
data = next((f"{raw}/{f}" for f in ("emb.f16.bin", "emb.bin", "emb.npy") if os.path.exists(f"{raw}/{f}")), None)
if data is None:
    sys.exit(f"no token embeddings in {raw}")
c.update(data=data, doclens=f"{raw}/doclens.bin", threads=threads)
if "amx_bf16" not in open("/proc/cpuinfo").read():
    c["partition"]["backend"] = "auto"
c["onepass"] = {"assign_source": "reread"}
json.dump(c, open(out, "w"), indent=1)
PY
    clean() { rm -rf "$b" "$p"; for x in $DRIVES; do $SUDO rm -rf "$x/mars-$d-scratch" "$x/mars-$d-scratch-planes"; done; }
    clean; mkdir -p "$T"
    drop_caches
    "${build[@]}" > "$OUT/$d.build.log" 2>&1 || die "$d: mars_build (see $OUT/$d.build.log)"
    cp -as "$b" "$p" && rm "$p/manifest.json" && cp "$b/manifest.json" "$p/"
    "${planes[@]}" > "$OUT/$d.planes.log" 2>&1 || die "$d: mars_bundle planes (see $OUT/$d.planes.log)"
    cp "$b/manifest.json" "$OUT/$d.manifest.json"; cp "$p/manifest.json" "$OUT/$d-planes.manifest.json"
    log "table8 $d: build $(cut -d' ' -f1 "$OUT/$d.build.time") s, planes $(cut -d' ' -f1 "$OUT/$d.planes.time") s"
    [ "${KEEP:-0}" = 1 ] || clean
done
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/table8.py" "$OUT"
