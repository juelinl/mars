#!/bin/bash
# WARP's search environment: the measured conda environment (warp: PLAID's environment plus WARP's pip packages,
# README.md), and WARP's C++ extensions (upstream's flags, -march=native) compiled once for this CPU into
# $ROOT/build/torch_ext_warp, before any multi-worker run (torch caches extensions by name only: never copy that
# directory from another host).
#   baseline/warp/setup.sh
# The from-scratch index build uses two other environments (XTR encoding and WARP's indexer on a GPU), which
# index.sh creates when it needs them.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
unpack_env warp
P=$ROOT/envs/warp X=$ROOT/build/torch_ext_warp; mkdir -p "$X"
(cd /tmp && CUDA_VISIBLE_DEVICES= PATH=$P/bin:$PATH PYTHONPATH=$HERE/upstream TORCH_EXTENSIONS_DIR=$X \
    "$P/bin/python" -c "
import torch, warp
from warp.engine.search.index_storage import IndexScorerWARP
from warp.engine.search.parallel.parallel_index_storage import ParallelIndexScorerWARP
IndexScorerWARP.try_load_torch_extensions(False); ParallelIndexScorerWARP.try_load_torch_extensions(False)
print('warp:', warp.__file__, 'torch', torch.__version__, 'extensions built')" > "$X.log" 2>&1) ||
    { tail -20 "$X.log" >&2; die "WARP extensions (see $X.log)"; }
log "$(tail -1 "$X.log")"
