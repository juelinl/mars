# shellcheck shell=bash
# Helpers shared by the system entry points (mars/*.sh, baseline/*/*.sh) and the experiments. Source it; it loads
# script/config.sh. Bash 3.2 compatible (the dry run works on a laptop).
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY=$REPO/script/py
source "$REPO/script/config.sh"

log() { echo "[$(date -u +%FT%T)] $*" >&2; }
die() { log "ERROR: $*"; exit 1; }

# Evaluation queries and exact top-100 ground truth of a corpus (HotpotQA: the BEIR test split). QSET=heldout or
# heldout2: a held-out query set instead (set 1 or set 2; Section 7.7), for every system's search.sh and the summaries.
queries_of() {
    if [ -n "${QSET:-}" ]; then echo "$DATA/$1/raw/$QSET/queries.bin"
    elif [ "$1" = hotpot ]; then echo "$DATA/$1/raw/test/queries.bin"; else echo "$DATA/$1/raw/queries.bin"; fi
}
gt_of() {
    if [ -n "${QSET:-}" ]; then echo "$DATA/$1/raw/$QSET/gt.tsv"
    elif [ "$1" = hotpot ]; then echo "$DATA/$1/raw/test/gt.tsv"; else echo "$DATA/$1/raw/gt.tsv"; fi
}
qrels_of() { if [ "$1" = hotpot ]; then echo "$DATA/$1/raw/test/qrels.tsv"; else echo "$DATA/$1/raw/qrels.tsv"; fi; }
nq_of() {  # queries.bin starts with the query count (int32)
    if [ -f "$1" ]; then od -An -td4 -N4 "$1" | tr -d ' '; elif [ "${DRY_RUN:-0}" = 1 ]; then echo ALL; else die "missing $1"; fi
}

# launch CMD...: run the search command in place of the calling script (with $ROOT/tmp for its scratch files), or
# print it when DRY_RUN=1 (arguments quoted only where the shell needs it).
launch() {
    local a s="" plain='^[A-Za-z0-9_./=:,+@%$-]+$'
    if [ "${DRY_RUN:-0}" = 1 ]; then
        for a in "$@"; do
            a=${a//":$PATH"/':$PATH'}  # the caller's PATH, not its value
            if [[ $a =~ $plain ]]; then s="$s $a"; else s="$s $(printf '%q' "$a")"; fi
        done
        echo "${s# }"; exit 0
    fi
    mkdir -p "$ROOT/tmp"
    exec "$@"
}

# s3 ARGS...: the AWS CLI's s3 command with the bucket's endpoint, region and credentials (script/s3.conf).
s3() {
    local a=()
    [ -n "${S3_ENDPOINT:-}" ] && a+=(--endpoint-url "$S3_ENDPOINT")
    [ -n "${S3_REGION:-}" ] && a+=(--region "$S3_REGION")
    [ -n "${S3_PROFILE:-}" ] && a+=(--profile "$S3_PROFILE")
    [ "${S3_UNSIGNED:-0}" = 1 ] && a+=(--no-sign-request)
    aws "${a[@]}" s3 "$@"
}

# fetch SRC DST: copy a file (or, with a trailing / on SRC, a directory) from the data store, unless DST exists.
fetch() {
    local src=$1 dst=$2
    [ -e "$dst" ] && return 0
    [ -n "${STORE:-}" ] || die "no data store for $dst: set S3_BUCKET or STORE (script/s3.conf)"
    mkdir -p "$(dirname "$dst")"
    case $src in
        s3://*/) s3 cp --recursive --only-show-errors "$src" "$dst.part" ;;
        s3://*) s3 cp --only-show-errors "$src" "$dst.part" ;;
        */) cp -a "${src%/}" "$dst.part" ;;
        *) cp -a "$src" "$dst.part" ;;
    esac && mv "$dst.part" "$dst" || die "fetch $src"
}

# fetch_raw DATASET [fp32|queries]: a corpus's queries, ground truth, document lengths and token embeddings into
# $DATA/<d>/raw/. The store keeps the embeddings as a lossless float16 copy (MARS builds from it directly); fp32
# also rebuilds the original float32 file, checked against its SHA-256, which LEMUR and GEM rerank with; queries
# leaves the embeddings out (a search over a downloaded index that never reads them). With the float32 file already
# in raw/ (emb.bin), the float16 copy is not fetched: MARS builds the same index from either.
fetch_raw() {
    local d=$1 r=$DATA/$1/raw f files="queries.bin gt.tsv doclens.bin emb.f16.bin.json emb.f16.bin"
    case $d in lotte | hotpot | msmarco) ;;
    wiki | msmarco2)  # the larger corpora of Figure 9: float16 .npy embeddings (0.6 and 1.9 TB), no relevance labels
        [ "${2:-}" = fp32 ] && die "$d: no float32 copy in the store (Figure 9 runs MARS and PLAID, which read emb.npy)"
        files="queries.bin gt.tsv doclens.bin"
        [ "${2:-}" = queries ] || [ -s "$r/emb.f16.bin" ] || [ -s "$r/emb.bin" ] || files="$files emb.npy.json emb.npy"
        for f in $files; do fetch "$STORE/$d/raw/$f" "$r/$f"; done
        return 0 ;;
    *)  # any other corpus (the user's own): local files only, nothing in the store
        for f in queries.bin gt.tsv doclens.bin; do [ -s "$r/$f" ] || die "$d: no $r/$f (dataset/README.md)"; done
        [ "${2:-}" = queries ] || [ -s "$r/emb.npy" ] || [ -s "$r/emb.f16.bin" ] || [ -s "$r/emb.bin" ] ||
            die "$d: no token embeddings in $r (emb.f16.bin, emb.bin or emb.npy; dataset/README.md)"
        return 0 ;;
    esac
    { [ "${2:-}" = queries ] || [ -s "$r/emb.bin" ]; } && files="queries.bin gt.tsv doclens.bin"
    for f in $files; do fetch "$STORE/$d/raw/$f" "$r/$f"; done
    if [ "$d" = hotpot ]; then
        for f in queries.bin gt.tsv; do fetch "$STORE/$d/raw/test/$f" "$r/test/$f"; done
        fetch "$STORE/$d/raw/test/qrels-test.tsv" "$r/test/qrels.tsv"
    else
        fetch "$STORE/$d/raw/qrels/qrels-norm.tsv" "$r/qrels.tsv"
    fi
    if [ "${2:-}" = fp32 ] && [ ! -s "$r/emb.bin" ]; then
        python3 "$PY/f16_to_f32.py" "$r/emb.f16.bin" "$r/emb.bin" || die "$d: float32 restore"
    fi
}

# fetch_heldout DATASET: the corpus's two held-out query sets, disjoint from the evaluation queries and from each other
# (Tables 7 and 8), each with its exact top-100: $DATA/<d>/raw/heldout (set 1) and raw/heldout2 (set 2).
fetch_heldout() {
    local d=$1 s f
    for s in heldout heldout2; do
        for f in queries.bin gt.tsv; do fetch "$STORE/$d/raw/$s/$f" "$DATA/$d/raw/$s/$f"; done
    done
}

# unpack_env NAME: the baseline's conda environment exactly as measured (conda-pack archive in $STORE/envs/, checked
# against its SHA-256) -> $ROOT/envs/NAME. Each baseline's README lists how the environment was created.
unpack_env() {
    local e=$1 E=$ROOT/envs/$1 t=$ROOT/tmp
    [ -f "$E/.unpacked" ] && return 0
    mkdir -p "$t"
    fetch "$STORE/envs/$e.tar.gz" "$t/$e.tar.gz"; fetch "$STORE/envs/$e.tar.gz.sha256" "$t/$e.tar.gz.sha256"
    (cd "$t" && sha256sum -c "$e.tar.gz.sha256" > /dev/null) || die "env $e: checksum"
    rm -rf "$E"; mkdir -p "$E" && tar xzf "$t/$e.tar.gz" -C "$E" && "$E/bin/python" "$E/bin/conda-unpack" || die "env $e: unpack"
    # pip launchers keep the path the environment was packed from: point them at this one
    grep -rlI "/envs/$e/bin/python" "$E/bin" 2>/dev/null | xargs -r sed -i "s#^\#!.*/envs/$e/bin/python#\#!$E/bin/python#"
    touch "$E/.unpacked"; rm -f "$t/$e.tar.gz"
}

# fetch_upstream DIR URL COMMIT PATCH...: the upstream repository at COMMIT in DIR, with our patches applied (in order;
# idempotent). For upstream code without a license, which this repository does not redistribute.
fetch_upstream() {
    local dir=$1 url=$2 commit=$3 p; shift 3
    if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" != "$commit" ]; then
        rm -rf "$dir"; mkdir -p "$dir" && git -C "$dir" init -q && git -C "$dir" fetch -q --depth 1 "$url" "$commit" &&
            git -C "$dir" checkout -q FETCH_HEAD || die "fetch $url at $commit"
    fi
    for p in "$@"; do
        if git -C "$dir" apply --check "$p" 2>/dev/null; then git -C "$dir" apply "$p"
        else git -C "$dir" apply --reverse --check "$p" 2>/dev/null || die "patch $(basename "$p") does not apply"; fi
    done
}

# smt on|off: hyperthreading on or off for the runs measured with it off (Table 4's all-DRAM Chimera-CPU row and
# Figure 1a's bar, one query per core, as the paper's: /sys/devices/system/cpu/smt/control, needs root). The experiment switches it back on.
smt() {
    local c=/sys/devices/system/cpu/smt/control
    [ "${DRY_RUN:-0}" = 1 ] && { log "hyperthreading $1 (dry run)"; return 0; }
    if [ -w $c ] || [ -n "$SUDO" ]; then echo "$1" | $SUDO tee $c > /dev/null 2>&1; sleep 5; fi
    log "hyperthreading $1: smt/active $(cat /sys/devices/system/cpu/smt/active 2>/dev/null || echo unknown), $(nproc) CPUs online"
}

drop_caches() { sync; echo 3 | $SUDO tee /proc/sys/vm/drop_caches > /dev/null 2>&1 || log "page cache not dropped (needs root)"; }

# rotate K ITEM...: the items starting at position K mod N (repeat K runs them in this order).
rotate() { local k=$1; shift; local a=("$@") n=$# i; for ((i = 0; i < n; i++)); do echo "${a[$(((i + k) % n))]}"; done; }

# tier_dirs NAME...: the directories holding the tier files of MARS index variants (NAME: mars-<dataset>-<variant>),
# one per line: DRIVE/NAME for each drive in DRIVES, or, without DRIVES (one drive, no striping), the variant's own
# base/ folder under $DATA.
tier_dirs() {
    local n x rest
    for n in "$@"; do
        if [ -n "${DRIVES// /}" ]; then
            for x in $DRIVES; do echo "$x/$n"; done
        else
            rest=${n#mars-}; echo "$DATA/${rest%%-*}/mars/${rest#*-}/base"
        fi
    done
}

# rewrite_under DIR...: rewrite every regular file under the directories (same bytes, newly written blocks).
# A failed copy (e.g. a full file system) is removed and the status is nonzero.
rewrite_under() {
    find "$@" -type f ! -name '*.refresh' 2>/dev/null | {
        local f bad=0
        while IFS= read -r f; do
            if ! { $SUDO cp --sparse=never --preserve=all "$f" "$f.refresh" && $SUDO mv -f "$f.refresh" "$f"; }; then
                $SUDO rm -f "$f.refresh"; bad=1
                echo "refresh failed: $f ($(du -h "$f" | cut -f1); $(df -h --output=avail "$f" | tail -1 | tr -d ' ') free)" >&2
            fi
        done
        exit $bad
    }
}

# refresh NAME...: rewrite the tier files of MARS index variants (tier_dirs), then trim the freed blocks. The drives
# read freshly written data at a reproducible rate and slow down under sustained reads, so every MARS process that
# reads SSD starts right after its files are rewritten (20-40 s for one corpus).
refresh() {
    local x n dirs=() pids=() bad=0
    [ "${DRY_RUN:-0}" = 1 ] && { log "refresh: $* (dry run)"; return 0; }
    if [ -n "${DRIVES// /}" ]; then  # one job per drive
        for x in $DRIVES; do
            dirs=(); for n in "$@"; do dirs+=("$x/$n"); done
            rewrite_under "${dirs[@]}" & pids+=($!)
        done
        for x in "${pids[@]}"; do wait "$x" || bad=1; done; sync
        for x in $DRIVES; do $SUDO fstrim "$x" > /dev/null 2>&1 & done
    else
        while IFS= read -r x; do dirs+=("$x"); done < <(tier_dirs "$@")
        rewrite_under "${dirs[@]}" || bad=1; sync
        $SUDO fstrim "$(df -P "$DATA" | awk 'NR == 2 {print $6}')" > /dev/null 2>&1 &
    fi
    wait; drop_caches
    [ $bad = 0 ] || die "refresh of $* failed (above): each file is copied once, so its drive needs that much free space"
}

# finished OUT: whether measure OUT ... already produced a summary (a restarted experiment skips it).
finished() { [ "${DRY_RUN:-0}" != 1 ] && [ -s "$1.sum.tsv" ] && [ "$(wc -l < "$1.sum.tsv")" -gt 1 ]; }

# plan_groups PLANS DATASET "SYSTEM..." DIR: the experiment's cells for one corpus, grouped by (system, configuration):
# writes DIR/<system>-<config>.plan (the group's settings, '/' in the configuration written '_') and prints the
# group names. One group = one search process.
plan_groups() {
    mkdir -p "$4"
    awk -F'\t' -v d="$2" -v systems=" $3 " -v dir="$4" '
        !/^#/ && $1 == d && index(systems, " " $3 " ") {
            g = $3 "-" $4; gsub("/", "_", g); f = dir "/" g ".plan"
            if (!(g in seen)) { seen[g] = 1; printf "" > f; print g }
            if (!((f, $5) in row)) { row[f, $5] = 1; print $5 > f }
        }' "$1"
}

# measure OUT DATASET SYSTEM CONFIG PLAN: one search process over PLAN under memrun.py (peak PSS of its process tree)
# -> OUT.out (the search output), OUT.err, OUT.mem.json, OUT.sum.tsv (summarize.py: qps and recall per setting).
# MARS runs as the measured runs did (as root, memory sampled every 0.2 s when a tier is on SSD); before a baseline
# process the page cache is dropped. MEMRUN=0: no memory sampler and no OUT.mem.json (PLAID's throughput in Figure 9:
# the sampler walks every page of every forked worker and slows PLAID; its memory comes from a separate run);
# KEEP_CACHE=1: the page cache is kept (PLAID's memory-mapped index, warm as deployed).
measure() {
    local out=$1 d=$2 sys=$3 cfg=$4 plan=$5 dir iv=1 pre=() name
    name=$(basename "$out")
    if [ "$sys" = mars ]; then dir=$REPO/mars; else dir=$REPO/baseline/$sys; fi
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "# $name"; bash "$dir/search.sh" "$d" "$cfg" "$plan"; return; fi
    finished "$out" && { log "$name: done earlier"; return 0; }
    if [ "$sys" = mars ]; then
        [[ $cfg == dram* ]] || iv=0.2
        [ -n "$SUDO" ] && pre=($SUDO --preserve-env=ROOT,DATA,DRIVES,CPUS,NCPU,MEMNODE,KERNELS,DEVICE,NQ,QSET)
    elif [ "${KEEP_CACHE:-0}" != 1 ]; then
        drop_caches
    fi
    if [ "${MEMRUN:-1}" = 0 ]; then
        ${pre[@]+"${pre[@]}"} bash "$dir/search.sh" "$d" "$cfg" "$plan" > "$out.out" 2> "$out.err" < /dev/null || true
    else
        ${pre[@]+"${pre[@]}"} env MEMRUN_INTERVAL_S=$iv python3 "$PY/memrun.py" "$name" "$out.mem.json" -- \
            bash "$dir/search.sh" "$d" "$cfg" "$plan" > /dev/null 2>&1 < /dev/null || true
        mv "$out.mem.json.stdout" "$out.out" 2>/dev/null; mv "$out.mem.json.stderr" "$out.err" 2>/dev/null
    fi
    local gt; gt=$(gt_of "$d")
    if [ "$sys" = warp ]; then gt=$DATA/$d/xtr/gt.tsv; fi  # WARP runs XTR's queries: their exact top-100 under XTR
    python3 "$PY/summarize.py" "$gt" "$out.out" > "$out.sum.tsv" 2>/dev/null || true
    if [ -s "$out.sum.tsv" ] && [ "$(wc -l < "$out.sum.tsv")" -gt 1 ]; then
        log "$name: $(awk -F'\t' 'NR > 1 {printf "%s %.1f qps R@100 %s; ", $2, $3, $7}' "$out.sum.tsv")$([ -s "$out.mem.json" ] && echo "peak $(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['pss_total_gib'])" "$out.mem.json") GiB")"
    else
        log "$name: FAILED ($(tail -1 "$out.err" 2>/dev/null))"
    fi
}
