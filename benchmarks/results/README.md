# Differentiable-ocean research record

The [experiment report](../../doc/paper/veros-experiments.md) describes the 35-case baseline. The [evidence index](../../doc/paper/veros-experiment-evidence.json) identifies the original reports by path and SHA-256. The [completion gates](../../doc/design/optimization-completion-gates.md) record the scope and outstanding checks for each capability.

This branch captures the combined checkout based on commit `dabc396c8`, along with text results, specifications, logs, verification scripts, and source files. Arrays, checkpoints, compiled outputs, ZIP archives, and symbolic links are omitted. Frozen reports retain their original paths and hashes. Reproducing some runs requires regenerating the associated binary artifacts.

[Preserved source patches](preserved-source) include the complete tracked diff of the combined checkout and local prepared-column work. The [worktree manifest](preserved-source/prepared-column-worktrees.json) pairs each saved commit series and working-tree patch with its original base and head.
