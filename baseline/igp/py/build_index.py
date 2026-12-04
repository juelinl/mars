#!/usr/bin/env python3
"""Build an IGP index with upstream's pipeline (eval_igp.approximate_solution_build_index), as the paper's were built.

  build_index.py --dataset D --n-bit B --data-root ROOT --local-data-root OUT --module-dir DIR [--upstream DIR]

Reads ROOT/D/raw/{data.bin,doclens.bin} (float32 token embeddings and document lengths); writes
OUT/Index/D/IGP-n_centroid_<C>-n_bit_<B>/ with C = int(16 sqrt(tokens)). Needs torch and faiss with a GPU, and the
IGP module (DIR/IGP*.so) built from the patched upstream tree.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["lotte", "msmarco", "hotpot"])
    parser.add_argument("--local-data-root", required=True)
    parser.add_argument(
        "--n-bit",
        type=int,
        default=4,
        choices=[1, 2, 4, 8],
        help="Residual scalar quantization bits. Default: 4.",
    )
    parser.add_argument("--data-root", required=True,
                        help="GPU_MVR_DATASET_ROOT: <root>/<dataset>/raw/{data.bin,doclens.bin}")
    parser.add_argument("--module-dir", required=True, help="directory holding the IGP module (IGP*.so)")
    parser.add_argument("--upstream", default=str(Path(__file__).resolve().parents[1] / "upstream"))
    args = parser.parse_args()

    igp_root = Path(args.upstream)
    sys.path.insert(0, str(igp_root / "script" / "evaluation"))
    sys.path.insert(1, args.module_dir)
    sys.path.insert(2, str(igp_root))

    from script.data import dataset_io, util
    from script.evaluation import eval_igp
    import IGP

    os.environ.setdefault("IGP_DATA_MODE", "binary")
    os.environ["GPU_MVR_DATASET_ROOT"] = args.data_root
    os.environ["IGP_LOCAL_DATA_ROOT"] = args.local_data_root

    username = ""
    dataset = args.dataset
    module_name = "IGP"

    item_n_vec_l = dataset_io.load_doclens(username=username, dataset=dataset).astype(np.uint32)
    n_item = int(item_n_vec_l.shape[0])
    n_vecs = int(np.sum(item_n_vec_l, dtype=np.uint64))
    vec_dim = dataset_io.embedding_dim(username=username, dataset=dataset)
    n_centroid = util.paper_n_centroid(n_vecs)
    n_bit = args.n_bit

    constructor_insert_item = {
        "item_n_vec_l": item_n_vec_l.tolist(),
        "n_item": n_item,
        "vec_dim": vec_dim,
        "n_centroid": n_centroid,
        "n_bit": n_bit,
    }
    build_index_suffix = f"n_centroid_{n_centroid}-n_bit_{n_bit}"

    print("module_file", IGP.__file__, flush=True)
    print("dataset", dataset, "docs", n_item, "tokens", n_vecs, "vec_dim", vec_dim, flush=True)
    print("n_centroid", n_centroid, "n_bit", n_bit, flush=True)
    print("local_data_root", dataset_io.local_data_root(), flush=True)
    print("index_dir", dataset_io.index_dir(dataset), flush=True)

    eval_igp.approximate_solution_build_index(
        username=username,
        dataset=dataset,
        constructor_insert_item=constructor_insert_item,
        module=IGP,
        module_name=module_name,
        build_index_config={"n_centroid_f": util.paper_n_centroid, "n_bit": n_bit},
        build_index_suffix=build_index_suffix,
        save_index=True,
    )

    print("done", dataset_io.index_dir(dataset) / f"{module_name}-{build_index_suffix}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
