# shellcheck shell=bash
# Machine and data settings, sourced by script/run.sh. Every value can be overridden from the environment.
# The defaults describe the paper's machine: AWS i7i.metal-24xl (one Xeon 8559C, 48 cores / 96 hyperthreads with the
# siblings at +48, AMX, 768 GiB DRAM, six 3.75 TB NVMe drives, each its own ext4 file system at /mnt/d0 .. /mnt/d5).

# The corpora and the constructed indexes: dataset/ at the repository root (dataset/README.md), or elsewhere.
export DATA=${DATA:-$REPO/dataset}
# Environments, builds, scratch files and results: work/ at the repository root (not tracked), or elsewhere.
export ROOT=${ROOT:-$REPO/work}
# MARS stripes its SSD tiers over these directories, one per drive (two or more), in 512 KiB units; empty (a machine
# with one drive): the tiers stay as plain files in the index folders under DATA, which then belongs on that drive.
export DRIVES=${DRIVES-"/mnt/d0 /mnt/d1 /mnt/d2 /mnt/d3 /mnt/d4 /mnt/d5"}  # DRIVES= (set, empty): no striping

# CPUs and memory node every run is bound to, and the hardware thread count.
export CPUS=${CPUS:-0-95} NCPU=${NCPU:-96} MEMNODE=${MEMNODE:-0}
# mars_search --kernels: the paper's AMX kernels. Without AMX, KERNELS=auto (the best this CPU has) runs at another
# speed and returns the same documents, except in the hybrid placement's progressive reranking, whose high-plane
# pass uses an int8 query only with AMX (16-bit otherwise: slightly different bounds and low-plane reads).
# mars_search --device: how MARS sizes and merges its SSD reads, i7i (the paper's drives) or generic. It sets the bytes
# read per query (Figure 1b), not the results.
export KERNELS=${KERNELS:-amx} DEVICE=${DEVICE:-i7i}
# Privileged steps: dropping the page cache, rewriting SSD files, and the MARS runs (as measured). SUDO= skips sudo.
export SUDO=${SUDO-sudo}
# Hyperthreading for the runs the paper measured with it off (Figure 1a, Figure 5, merge_profile): switch (off for those
# runs, back on after; needs root) or keep (as it is, e.g. on a shared machine: the percore option still runs one
# thread per physical core, with the siblings idle but online).
export SMT=${SMT:-switch}

# The data store: the S3 bucket, endpoint, region and credentials in script/s3.conf. STORE (an s3:// URL or a local
# directory, laid out as <dataset>/raw/, <dataset>/<system>/..., envs/) and MARS_BACKUP (MARS's partition and orders
# per corpus, {d} = corpus) default to the bucket's.
# With S3_BUCKET and STORE both empty, nothing is fetched.
source "$(dirname "${BASH_SOURCE[0]}")/s3.conf"
export S3_BUCKET S3_ENDPOINT S3_REGION S3_PREFIX S3_PROFILE S3_UNSIGNED
[ -n "${STORE:-}" ] || { [ -z "$S3_BUCKET" ] || STORE=s3://$S3_BUCKET/$S3_PREFIX; }
export STORE=${STORE:-}
[ -n "$S3_MARS_BACKUP" ] || { [ -z "$STORE" ] || S3_MARS_BACKUP="$STORE/{d}/mars/backup"; }
export MARS_BACKUP=${MARS_BACKUP:-$S3_MARS_BACKUP}

# The corpora, in the order the experiments run them.
export DATASETS=${DATASETS:-"lotte hotpot msmarco"}
