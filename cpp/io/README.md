# io

Reading tier files from SSD and loading them into DRAM. `striped_file.hpp`: a tier file as one file or striped over
several drives (MARS's own RAID 0). `uring_reader.hpp`: one io_uring ring for O_DIRECT reads. `fetch.hpp`: a stage's
record reads (IVF leaves, flat records, residual records) as page-aligned extents read by the stage's own workers,
each on its own ring, and consumed as they complete; `fetch_job` and `fetch_trickle` split a read across other work.
`bulk_read.hpp`: whole-file loads for the DRAM-resident tiers. `load_steps.hpp`: where a load's time goes.

Depends on: core, exec, config (and the vendored liburing).
