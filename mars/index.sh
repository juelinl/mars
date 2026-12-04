#!/bin/bash
# Build MARS's index for one corpus, and the variant with its residuals split into high and low planes that progressive
# reranking reads.
#   mars/index.sh DATASET [--download] [--variant fastscan|docorder|docorder-fastscan] [--drives N]
# Default, from scratch (CPU only, one process): mars_build --onepass with build.json, the paper's configuration
# (rotation, two-level k-means partition with 524,288 leaves, one-bit tiers, eight-bit residuals, placement by the
# one-bit Chamfer kNN graph). On the paper's machine: 3-6 minutes per corpus, peak memory 16-36 GiB (Table 8).
# --download: the paper's index exactly. The store keeps its partition and placement orders (a few GB per corpus);
# the index is rebuilt from them in 1-2 minutes, and every file's checksum must equal the paper's index's (as rebuilt by
# this engine, whose identities hash 64-bit token positions).
# --variant: also an index variant that differs from the final index in one respect, built from the same partition
# (the store's after --download; recomputed, and the same, after a build from scratch) and from the placement orders
# the final index stores (its orders/ folder, named in its manifest):
#   fastscan           the flat records in RaBitQ-Library's 32-token FastScan layout, for search.sh's rabitq option
#                      (Figure 5)
#   docorder           no similarity placement: documents and IVF leaves in document-ID order, for the docorder
#                      option (Table 6's second row)
#   docorder-fastscan  both: Chimera-CPU's index, for rabitq+docorder (Table 4's Chimera-CPU rows, Table 6's first
#                      row, Figure 1a's Chimera-CPU bar)
# --drives N: also the final index and its planes striped over the first N drives of DRIVES only (Figure 6 and Figure 8's drive panel; N = 1:
#   unstriped, on the first drive), from the final index's configuration (the same partition and orders):
#   $DATA/<d>/mars/final-d<N>, planes-d<N>
# Output:
#   $DATA/<d>/mars/final     the index (all tiers, eight-bit residuals, its placement orders); shards in
#                            DRIVE/mars-<d>-final
#   $DATA/<d>/mars/planes    the same index with the residuals split into the high and low four-bit planes
#                            (progressive reranking); shards in DRIVE/mars-<d>-planes, the other tiers linked to final's
#   $DATA/<d>/mars/<variant> with --variant; shards in DRIVE/mars-<d>-<variant>
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../script/sh/common.sh"
d=${1:?usage: mars/index.sh DATASET [--download] [--variant fastscan|docorder|docorder-fastscan]}; shift
download= variant= ndrives=
while [ $# -gt 0 ]; do
    case $1 in
        --download) download=--download; shift ;;
        --variant) variant=${2:?--variant fastscan|docorder|docorder-fastscan}; shift 2 ;;
        --drives) ndrives=${2:?--drives N}; shift 2 ;;
        *) die "unknown option $1" ;;
    esac
done
case ${variant:-none} in
    none | fastscan | docorder | docorder-fastscan) ;;
    *) die "variant $variant: fastscan, docorder or docorder-fastscan" ;;
esac
M=$DATA/$d/mars; R=$DATA/$d/raw; BK=$M/backup; B=$ROOT/build/mars
# MARS stripes its tiers over two or more drives; with one drive, DRIVES stays empty and the tiers are plain files
[ "$(echo $DRIVES | wc -w)" -ne 1 ] ||
    die "DRIVES lists one drive: leave it empty (the index's files then stay under DATA) and keep DATA on that drive"
roots() { local x; for x in $DRIVES; do echo --shard-root "$x/$1"; done; }  # mars_bundle's form
shards() { local x; for x in $DRIVES; do echo "$x/$1"; done; }             # mars_build's form
fetch_raw "$d"
mkdir -p "$M"

# build NAME CONFIG: mars_build --onepass CONFIG into $M/NAME, shards in DRIVE/mars-<d>-NAME
build() {
    rm -rf "${M:?}/$1"; for x in $DRIVES; do $SUDO rm -rf "$x/mars-$d-$1"; done
    "$B/mars_build" --onepass "$2" "$M/$1" $(shards "mars-$d-$1") > "$M/$1.log" 2>&1 ||
        die "$d: mars_build $1 (see $M/$1.log)"
    log "mars $d $1: $(grep -E 'bundle .* in' "$M/$1.log" | sed 's/^\[mars_build --onepass\] //')"
}

# same_as_paper INDEX: with --download, every file of INDEX has the checksum of the paper's index's. The store's
# manifest lists the final index's files and its high and low planes': final is compared without the planes, planes
# with.
same_as_paper() {
    [ "$download" = --download ] || return 0
    # MARS_CHECK=0: report the comparison but do not stop (a backup written by an earlier engine differs in the files
    # whose format changed since)
    local strict=${MARS_CHECK:-1}
    python3 - "$BK/manifest.json" "$1/manifest.json" <<'PY' ||
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
planes = {f for t in ("residual_hi", "residual_lo") for f in a.get("tiers", {}).get(t, {}).get("layouts", {}).values()}
want = {f: v for f, v in a["files"].items() if "residual_hi" in b.get("tiers", {}) or f not in planes}
diff = sorted(f for f in set(want) | set(b["files"])
              if want.get(f, {}).get("crc32c") != b["files"].get(f, {}).get("crc32c"))
print(f"{sys.argv[2].split('/')[-2]}: {len(want) - len(diff)} of {len(want)} files identical to the paper's index"
      + (f"; different: {diff}" if diff else ""))
sys.exit(1 if diff else 0)
PY
        { [ "$strict" = 0 ] && log "$d: $(basename "$1"): differs from the backup's manifest (MARS_CHECK=0: continuing)" && return 0; \
          die "$d: $(basename "$1"): the rebuilt index differs from the paper's"; }
}

if [ ! -s "$M/final/manifest.json" ]; then
    if [ "$download" = --download ]; then
        for f in config.json manifest.json partition-orders.tar.zst; do fetch "${MARS_BACKUP//\{d\}/$d}/$f" "$BK/$f"; done
        [ -s "$BK/orders/ivf.order.u32" ] || zstd -dc "$BK/partition-orders.tar.zst" | tar -C "$BK" -xf - || die "unpack $BK"
    fi
    # the configuration: build.json (from scratch: the build computes the placement orders and stores them in the
    # index) or the paper's partition and orders (--download). The embeddings: the store's float16 copy, else the
    # float32 original or a .npy array (dataset/README.md); all three give the same index.
    python3 - "$HERE/build.json" "$R" "$M/onepass.json" "$NCPU" "${download:+$BK}" "$d" <<'PY' || die "$d: no build configuration"
import json, os, sys
conf, raw, out, threads, backup, dataset = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]
c = json.load(open(conf))
# per-corpus settings (build.json's "datasets"): the larger corpora's partitions (Section 7.9: Wikipedia 4,096 coarse
# clusters and 2.1 M leaves from a 128 M-token sample, MS MARCO v2 8,192 and 8.4 M from 512 M), merged over the defaults
for k, v in c.pop("datasets", {}).get(dataset, {}).items():
    c[k] = {**c[k], **v} if isinstance(v, dict) else v
data = next((f"{raw}/{f}" for f in ("emb.f16.bin", "emb.bin", "emb.npy") if os.path.exists(f"{raw}/{f}")), None)
if data is None:
    sys.exit(f"no token embeddings in {raw} (emb.f16.bin, emb.bin or emb.npy)")
c.update(data=data, doclens=f"{raw}/doclens.bin", threads=threads)
if "amx_bf16" not in open("/proc/cpuinfo").read():
    c["partition"]["backend"] = "auto"           # without AMX: the best k-means kernel this CPU has
c["onepass"] = {}
if backup:
    c.update(encoded_from=f"{backup}/enc")
    c["onepass"] = {"doc_order": f"{backup}/orders/doc.order.u32", "ivf_order": f"{backup}/orders/ivf.order.u32"}
json.dump(c, open(out, "w"), indent=1)
PY
    build final "$M/onepass.json"
fi
same_as_paper "$M/final"

if ! grep -q residual_hi "$M/planes/manifest.json" 2>/dev/null; then
    rm -rf "$M/planes"; for x in $DRIVES; do $SUDO rm -rf "$x/mars-$d-planes"; done
    cp -as "$M/final" "$M/planes" && rm "$M/planes/manifest.json" && cp "$M/final/manifest.json" "$M/planes/"
    "$B/mars_bundle" planes "$M/planes" $(roots "mars-$d-planes") --stripe-unit 524288 > "$M/planes.log" 2>&1 ||
        die "$d: high and low planes (see $M/planes.log)"
    same_as_paper "$M/planes"
fi
log "mars $d: $M/final and $M/planes ready"

if [ -n "$variant" ] && [ ! -s "$M/$variant/manifest.json" ]; then
    # the final index's configuration and placement orders (stored in it; the manifest's build.orders names them),
    # with the variant's change: fastscan, the flat records in the FastScan layout; docorder, identity orders (as long
    # as the placement orders: document-ID order) in their place; docorder-fastscan, both
    python3 - "$M/onepass.json" "$M/final" "$M/$variant.json" "$variant" <<'PY' ||
import array, json, os, sys
final, index, out, variant = sys.argv[1:5]
c = json.load(open(final))
built = json.load(open(f"{index}/manifest.json")).get("build", {}).get("orders", {})
for kind in ("doc", "ivf"):
    name = built.get(kind, "")  # a path in the index (orders/doc.order.u32) or a name (chain: orders/doc.chain.u32)
    path = f"{index}/{name}" if "/" in name else f"{index}/orders/{kind}.{name}.u32"
    if not name or not os.path.exists(path):
        sys.exit(f"no {kind} order stored in {index}")
    if variant.startswith("docorder"):
        n, path = os.path.getsize(path) // 4, f"{out[:-len('.json')]}.{kind}.identity.u32"
        with open(path, "wb") as f:
            for start in range(0, n, 1 << 20):
                f.write(array.array("I", range(start, min(n, start + (1 << 20)))).tobytes())
    c["onepass"][f"{kind}_order"] = path
if variant.endswith("fastscan"):
    c["onepass"]["flat_layout"] = "32-aligned-nofactor"
json.dump(c, open(out, "w"), indent=1)
PY
        die "$d: no placement orders stored in $M/final (rebuild the final index)"
    build "$variant" "$M/$variant.json"
    log "mars $d: $M/$variant ready"
fi

if [ -n "$ndrives" ]; then
    # the final index over the first N drives: N >= 2 striped as the final index is (shards in DRIVE/mars-<d>-final-dN);
    # N = 1 unstriped, its folder on the first drive (linked from $M/final-d1)
    all=($DRIVES)
    [ ${#all[@]} -ge 2 ] && [ "$ndrives" -ge 1 ] && [ "$ndrives" -le ${#all[@]} ] ||
        die "--drives $ndrives: needs DRIVES with at least two drives and 1 <= N <= ${#all[@]}"
    b=$M/final-d$ndrives p=$M/planes-d$ndrives
    if [ ! -s "$b/manifest.json" ]; then
        rm -rf "$b"; for x in $DRIVES; do $SUDO rm -rf "$x/mars-$d-final-d$ndrives"; done
        target=$b sub=()
        if [ "$ndrives" = 1 ]; then target=${all[0]}/mars-$d-final-d1; $SUDO mkdir -p "$(dirname "$target")"
        else for x in "${all[@]:0:$ndrives}"; do sub+=("$x/mars-$d-final-d$ndrives"); done; fi
        "$B/mars_build" --onepass "$M/onepass.json" "$target" ${sub[@]+"${sub[@]}"} > "$M/final-d$ndrives.log" 2>&1 ||
            die "$d: mars_build over $ndrives drives (see $M/final-d$ndrives.log)"
        [ "$target" = "$b" ] || ln -sfn "$target" "$b"
        log "mars $d over $ndrives drives: $(grep -E 'bundle .* in' "$M/final-d$ndrives.log" | sed 's/^\[mars_build --onepass\] //')"
    fi
    if ! grep -q residual_hi "$p/manifest.json" 2>/dev/null; then
        rm -rf "$p"; for x in $DRIVES; do $SUDO rm -rf "$x/mars-$d-planes-d$ndrives"; done
        proots=(); [ "$ndrives" -gt 1 ] && for x in "${all[@]:0:$ndrives}"; do proots+=(--shard-root "$x/mars-$d-planes-d$ndrives"); done
        if [ "$ndrives" = 1 ]; then
            target=${all[0]}/mars-$d-planes-d1; rm -rf "$target"; cp -as "$(readlink -f "$b")" "$target"; ln -sfn "$target" "$p"
        else cp -as "$b" "$p"; fi
        rm "$p/manifest.json" && cp "$b/manifest.json" "$p/"
        "$B/mars_bundle" planes "$p" ${proots[@]+"${proots[@]}"} --stripe-unit 524288 > "$M/planes-d$ndrives.log" 2>&1 ||
            die "$d: high and low planes over $ndrives drives (see $M/planes-d$ndrives.log)"
    fi
    log "mars $d: $b and $p ready"
fi
