# exec

How work runs in parallel: `exec::pool`, persistent worker threads shared by every team built on it, and
`exec::team`, the workers one query runs on. Every parallel stage receives its team explicitly instead of reading
OpenMP's per-thread state, so several queries (query lanes) can run side by side. `affinity.hpp` pins threads.

Depends on: nothing in MARS (OpenMP and threads).
