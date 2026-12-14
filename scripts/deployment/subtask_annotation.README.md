# Qwen-first subtask annotation

This tool is for sparse, interval-level subtask labels in a LeRobot dataset. It
keeps automatic Qwen results separate from reviewed labels:

- `meta/episode_subtask_proposals.jsonl`: generated candidates; never training truth.
- `meta/episode_subtasks.jsonl`: labels explicitly saved by the reviewer.

Intervals are half-open (`[start_seconds, end_seconds)`). Gaps mean unlabelled,
not a negative label. The server rejects overlaps, unknown taxonomy IDs, and
intervals beyond an episode's duration.

Create a task-specific taxonomy first. The provided template is a starting
point, not a universal definition:

```bash
cp scripts/deployment/subtask_taxonomy.example.json /tmp/box_move_subtasks.json
```

Serve the reviewer locally:

```bash
.venv/bin/python scripts/deployment/subtask_annotation.py \
  --dataset-path /path/to/lerobot-dataset \
  --taxonomy /tmp/box_move_subtasks.json \
  --host 127.0.0.1 --port 8790
```

Open `http://127.0.0.1:8790`. Qwen candidates can be loaded into the editor,
then adjusted and saved. A save is the deliberate human approval boundary.

## Local Qwen batch proposals

Run an OpenAI-compatible local Qwen-VL server separately. For example, use the
model's supported vLLM release and expose it on `http://127.0.0.1:8000/v1`.
Then generate a small calibration batch before processing the full dataset:

```bash
.venv/bin/python scripts/deployment/subtask_annotation.py \
  --dataset-path /path/to/lerobot-dataset \
  --taxonomy /tmp/box_move_subtasks.json \
  --generate-proposals --episode-indices 0,1,2,3,4 \
  --qwen-base-url http://127.0.0.1:8000/v1 \
  --qwen-model Qwen2.5-VL-7B-Instruct --sample-count 12
```

Use `--episode-indices all` only after reviewing the calibration batch. The
tool samples frames uniformly for coarse localisation; use the browser to set
the exact boundary around contacts, occlusions, or ambiguous transitions.
