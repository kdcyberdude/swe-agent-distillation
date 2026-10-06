# Task references

- `benchmarks/task_ids.json` is the canonical, one-based task index. `#21` means the 21st instance ID in that file (`fastapi_5077`).
- Use this index for task numbers in the atlas, reports, and conversations. Show the original instance ID alongside the number when useful.
- Never renumber or reuse an existing number. `benchmarks/task_atlas/build.py` appends newly imported task IDs to the index. Experiment selections only filter which tasks are visible; they do not define task numbers.
