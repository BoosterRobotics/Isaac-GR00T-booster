# G1 Sonic progress SFT

This entry point trains only complete action horizons whose frames are all
labelled `positive` in the merged progress annotations. It does not copy or
rewrite parquet/video data.

Build the manifest once:

```bash
python scripts/build_progress_anchor_manifest.py \
  --dataset-path /Workspace/ns-liuxinpeng/projects/2026-08-07-progress-merged-v2 \
  --output-path /tmp/g1_positive_progress_anchors.jsonl
```

The default batch ranges are D1=`0-100`, D2=`101-159`, and D3=`160-209`.
Unknown annotation gaps are never included. The manifest records the action
horizon and dataset identity; training refuses a mismatch.

Run the two SFT comparisons:

```bash
PROGRESS_MANIFEST=/tmp/g1_positive_progress_anchors.jsonl \
  bash examples/G1Sonic/finetune_progress_sft.sh base

PROGRESS_MANIFEST=/tmp/g1_positive_progress_anchors.jsonl \
  bash examples/G1Sonic/finetune_progress_sft.sh a
```

Both runs default to four GPUs with batch 16 per GPU (global batch 64). The
`base` run trains for 20,000 steps, while the `a` run trains for 10,000 steps.

The `a` run defaults to A's `/Workspace2` `checkpoint-20000`. Override
`BASE_MODEL_PATH`, `OUTPUT_DIR`, `DATASET_PATH`, or `PROGRESS_MANIFEST` when
running on another machine.

## Offline AWR fine-tuning

Build the per-timestep transition manifest over all 210 episodes:

```bash
python scripts/build_progress_awr_manifest.py \
  --dataset-path /Workspace/ns-liuxinpeng/projects/2026-08-07-progress-merged-v2 \
  --output-path /tmp/g1_progress_awr_manifest.jsonl
```

Then start AWR from A's complete checkpoint. The default is four GPUs, global
batch 64, learning rate `1e-5`, and 12,000 total steps: 2,000 critic-only
warmup steps followed by 10,000 actor AWR steps:

```bash
OFFLINE_RL_MANIFEST=/tmp/g1_progress_awr_manifest.jsonl \
  bash examples/G1Sonic/finetune_progress_awr.sh
```

The critic retains all successes and failures, but the actor mask admits only
successful trajectories. It uses one offline transition per valid timestep
(the action target remains a 40-frame chunk), normalized returns, a detached
V(s) branch, and conservative AWR weights. During the 2,000-step critic warmup,
the actor loss is exactly zero. The following 10,000 steps use success-only AWR
with no unweighted BC anchor. Override the split with `MAX_STEPS`,
`AWR_CRITIC_WARMUP_STEPS`, and `AWR_BC_LOSS_COEF`.

The manifest detects each transition into active human control
(`control_source=1`) and assigns a full `-250` penalty on that frame; its effect
then propagates backward through the full-episode return. Override it with
`--takeover-reward`. Runtime chunking does not enter the offline transition
definition.

## RL reward contract

The A-to-off-policy-AWR run uses these raw reward labels:

| Signal | Raw reward |
| --- | ---: |
| positive progress | `+1` |
| unknown progress | `0` |
| no progress | `-1` |
| negative progress | `-5` |
| human takeover event | `-250` once per containing anchor |
| terminal success | `+500` once |
| terminal failure | `-500` once |

Each offline transition is one valid timestep with a 40-frame action target.
Adjacent action targets overlap by 39 frames. Monte Carlo targets are computed
backward on the complete episode frame timeline, including the terminal outcome,
then looked up at every valid action start. Thus the 40-frame action horizon
limits only where a training sample can start; it never truncates the return.
Unknown frames contribute zero and are recorded through
`awr_reward_valid_fraction`; they are not reclassified as no progress. The
configured `gamma=0.99` keeps its original 40-frame time basis; full-episode
returns use the equivalent per-frame discount `0.99 ** (1 / 40)` and are
normalized by `500` in the loss. Dense progress rewards are divided by 40 per
frame to preserve the old chunk-mean scale; sparse takeover and terminal events
retain their full magnitudes.

The value head pools the actor's VLM and state features. Its inputs are detached,
so critic gradients update the value head without moving the actor representation.
After the critic-only warmup, successful samples receive flow-matching weights
`exp((G - V) / beta)`, capped at `20`. Failure samples continue to train the
value target but never contribute action imitation. The default unweighted BC
coefficient is zero. This experiment deliberately does not add a Q head or full
IQL objective.
