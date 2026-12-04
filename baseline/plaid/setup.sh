#!/bin/bash
# PLAID's environment: the measured conda environment (plaid; upstream's conda_env_cpu.yml with faiss-cpu 1.7.4 from
# conda-forge, README.md), and ColBERT's C++ extensions compiled once for this CPU into $ROOT/build/torch_ext (torch
# caches extensions by name only: never copy that directory from another host).
#   baseline/plaid/setup.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
unpack_env plaid
P=$ROOT/envs/plaid; mkdir -p "$ROOT/build/torch_ext"
(cd /tmp && PATH=$P/bin:$PATH PYTHONPATH=$HERE/upstream TORCH_EXTENSIONS_DIR=$ROOT/build/torch_ext "$P/bin/python" -c "
import torch, colbert
from colbert.search.index_storage import IndexScorer
from colbert.search.strided_tensor import StridedTensor
from colbert.indexing.codecs.residual import ResidualCodec
for c in (IndexScorer, StridedTensor, ResidualCodec): c.try_load_torch_extensions(False)
print('plaid: colbert', colbert.__file__, 'torch', torch.__version__, 'extensions built')") || die "PLAID extensions"
