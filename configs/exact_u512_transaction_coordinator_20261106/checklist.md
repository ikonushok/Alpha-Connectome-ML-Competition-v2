# Exact-U512 transaction coordinator checklist

Status: HOLD / preparation only. This directory is a coordinator-owned source
contract, not a run evidence set. It does not authorize data access, inference,
scoring, publication, cleanup, commit, or push.

## Immutable transaction boundary

- Membership source: configs/universal_compare_u512.json.
- Ordered membership SHA256:
  f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d.
- Exactly 512 complete sequences, 10,240,000 processed rows and 10,189,312
  scored rows.
- U512 is a reused development comparison, not an independent holdout.
- One transaction may contain at most three finalists.
- The complete finalist set and every artifact SHA must be frozen before any
  finalist or coordinator observes U512 predictions, moments, targets, or
  scores.
- After the first U512 observation there is no tuning, finalist replacement,
  retry with a changed recipe, or sequential admission of another candidate.

## Admission gates

| Gate | Required evidence | Current state |
|---|---|---|
| G00 exact membership | Frozen ordered U512 identity, counts and contract | PASS_STATIC: config parses; 512 unique seq_ix; row counts recompute exactly |
| G01 T00 current control | One explicit A18/A16 control decision; exact artifact, metrics and SHA; atomically reconciled documents; sealed T00 checkpoint | BLOCKED |
| G02 finalist-set freeze | One to three finalist IDs, order, artifact identities and set SHA, all fixed before U512 | BLOCKED: set is empty |
| G03 independent selection gates | Independent Meta/selection PASS evidence for every finalist, completed before U512 | BLOCKED |
| G04 disjointness | Per-finalist Fit, Meta and Tune memberships plus exact overlap audit against U512; every overlap count is zero | BLOCKED |
| G05 comparison binding | Identical membership, scorer, mask, float32, clipping, weights, aggregation, causal state transitions and inference protocol for control and every finalist | BLOCKED |
| G06 artifact freeze | Model/config/scaler/runtime/inference artifacts and SHA manifests for every finalist | BLOCKED |
| G07 live stage preflight | Live CPU/RAM/GPU/VRAM/disk telemetry and an exact scoring-stage resource vector | WAITING; no resource lease is held |
| G08 explicit transaction authorization | A separate user command naming the exact transaction manifest SHA and frozen finalist set | BLOCKED; the preparation command is not run permission |
| G09 atomic publication freeze | Preimage hashes, complete result payload, reviewer PASS and all-or-nothing publication/rollback plan | WAITING |

Scoring admission is fail-closed. G00 must be promoted from static evidence to
the final reviewed transaction binding, and G00 through G09 must all be PASS.
The authorization must reference the exact frozen manifest SHA; an earlier
generic U512 permission is not reusable.

## Current control blocker

The inspected T00 checkpoint binds A16-ENS as current control and A18-ENS as a
better local U512 leader that was not promoted. It explicitly reports that no
promotion event exists. Current docs/model_results.md still calls A16 the
control while listing A18 above it, and its current SHA differs from the T00
source snapshot. Therefore the coordinator must not choose A16 or A18 by
inference.

T00 must publish one sealed atomic reconciliation that:

1. selects either A18-ENS or A16-ENS as the current control;
2. freezes exact t0, t1 and mean metrics;
3. freezes metrics, predictions, moments and control-artifact SHA256 values;
4. records the promote-A18 or explicitly-retain-A16 decision;
5. reconciles every canonical status/result document in one logical
   all-or-nothing publication;
6. records preimage and postimage hashes and a validation receipt.

## Per-finalist evidence checklist

For each finalist, before finalist-set freeze:

1. selection evidence names the fixed recipe and proves an independent
   Meta/selection gate completed without U512;
2. Fit, Meta and optional Tune ordered memberships have path, SHA256 and
   sequence counts;
3. a reviewed audit proves overlap(Fit ∪ Meta ∪ Tune, U512) = 0;
4. the artifact manifest freezes model weights, scaler/preprocessing, feature
   order, dtype, clipping, runtime and inference protocol;
5. scorer/mask/state binding is byte-identical or explicitly SHA-identical to
   the transaction binding;
6. leakage/reproducibility and validation verdicts are PASS for this exact
   frozen artifact;
7. the finalist has not seen U512 during selection and cannot be replaced after
   the set freeze.

## Work-conserving execution

- Before each stage, measure live CPU, RAM, GPU, VRAM and free disk. If CIM or
  one telemetry API fails, use another available source.
- Admit only the current stage. Do not reserve future CPU, RAM, GPU, VRAM,
  worker slots or disk growth.
- U512 scoring receives a just-in-time stage-only lease. GPU is never held
  during CPU/I/O-only work.
- If a stage does not fit, reduce its request or run an independent READY
  backfill. Never stop or monopolize foreign processes.
- After a durable checkpoint, release the lease immediately and record the
  release plus post-stage telemetry.

## Scratch and cleanup

- No scratch directory is created during coordinator preparation.
- A future run may use only its exact task-owned scratch root recorded in the
  frozen manifest.
- Cleanup requires an explicit path manifest, resolved-path containment,
  zero consumers, no glob, no symlink/reparse escape and before/after free
  bytes.
- Never delete durable evidence, protocol, memberships, reviews, weights,
  predictions/moments, shared caches with consumers, protected paths or an
  ancestor directory.
- Every cleanup receipt lists each deleted path and its measured size. An empty
  cleanup is recorded as not_required with deleted_paths=[].

## Transaction and publication rule

The frozen finalist set is evaluated once as one exact-U512 transaction.
Technical failure may retry only byte-identical work under the same manifest
and explicit retry authority; it never opens tuning or replacement.

Scientific results remain unpublished until all finalists and the frozen
control have durable evidence, reviewer validation succeeds, and the entire
result payload is prepared. The common table and scientific report are then
published as one logical transaction guarded by target preimage hashes, with
rollback on any partial failure. No partial row or preliminary score may become
visible.

