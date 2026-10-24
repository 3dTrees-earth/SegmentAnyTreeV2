# SegmentAnyTreeV2 recipe trained on the public FOR-instanceV2 training split (48 scenes; Zenodo record 16742708).
# Identical to configs/segmentanytreev2_forinstance_v3.py except for the data and the number of crops per epoch:
# loop 22 gives about the same number of optimizer steps as the v3 run (273 vs 278 iterations per epoch on 8 GPUs).
# This is the "SegmentAnyTreeV2 (v2)" row of the paper's baseline table: 89.0 % F1 on the FOR-instanceV2 test split.
#
# Launch (8 GPUs):  bash scripts/train.sh <run name> configs/segmentanytreev2_forinstance_v2.py
_base_ = ["segmentanytreev2_forinstance_v3.py"]

data_root = "data/FOR-instanceV2"
data = dict(
    train=dict(data_root=data_root, loop=22),
    val=dict(data_root=data_root),
    test=dict(data_root=data_root),
)
