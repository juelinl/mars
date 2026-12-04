#!/bin/bash
# LEMUR's environment and native code for this CPU: the measured conda environment (lemur-glass), LEMUR's MaxSim
# extension from upstream/ and pyglass d2296ec with patches/pyglass-graph-load-int64.patch (pyglass issue #23).
#   baseline/lemur/setup.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
unpack_env lemur-glass
P=$ROOT/envs/lemur-glass; T=$ROOT/tmp/lemur-build; G=$ROOT/tmp/pyglass; L=$ROOT/build/lemur; mkdir -p "$L" "$ROOT/tmp"
rm -rf "$T"; cp -r "$HERE/upstream" "$T"
(cd "$T" && CC=/usr/bin/gcc CXX=/usr/bin/g++ "$P/bin/python" -m pip install -q --no-deps --force-reinstall \
    --no-build-isolation . > "$L/lemur.build.log" 2>&1) || die "LEMUR extension (see $L/lemur.build.log)"
echo "pybind11<3" > "$ROOT/tmp/glass-constraints.txt"
rm -rf "$G"; git clone -q https://github.com/zilliztech/pyglass.git "$G"
(cd "$G" && git checkout -q d2296ec447d2374ee8f88c6d3b85be1b1e434ad3 && git apply "$HERE/patches/pyglass-graph-load-int64.patch" &&
    PIP_CONSTRAINT=$ROOT/tmp/glass-constraints.txt CC=/usr/bin/gcc CXX=/usr/bin/g++ \
    "$P/bin/python" -m pip install -q --no-deps --force-reinstall --no-build-isolation ./python > "$L/glass.build.log" 2>&1) ||
    die "pyglass (see $L/glass.build.log)"
# smoke test: Glass HNSW (SQ8U) recall against exact search on random data
(cd /tmp && "$P/bin/python" -c "
import glass, lemur, lemur.maxsim, numpy as np
X = np.random.default_rng(0).standard_normal((20000, 64)).astype(np.float32)
g = glass.Index(index_type='HNSW', metric='IP', quant='SQ8U', R=64, L=200).build(X)
s = glass.Searcher(graph=g, data=X, metric='IP', quantizer='SQ8U'); s.set_ef(200)
I, D = s.batch_search(X[:100], 100, 4)
ex = np.argsort(-(X[:100] @ X.T), 1)[:, :100]
print('lemur: glass recall@100 vs exact %.3f' % np.mean([len(set(a) & set(b)) / 100 for a, b in zip(I, ex)]))")
