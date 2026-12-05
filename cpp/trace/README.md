# trace

The per-query trace: each stage's wall time and reads, sub-stage timers when detailed, and the ID lists `mars_tune`
fits gamma from. A stage records into its entry with a `trace::span`; `mars_search` prints the traces as JSON rows.

Depends on: nothing in MARS.
