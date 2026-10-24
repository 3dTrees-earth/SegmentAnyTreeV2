# SegmentAnyTreeV2, reported model (paper, Sections 3.7-3.8): training recipe used for the released weights
# weights/segmentanytreev2_forinstance_v3.pth (FOR-instance v3 training split, 200 epochs, 8 x A100-40GB, about 35 h).
#
# PTv3 U-Net on a 0.1 m grid with first pooling stride 4, two-layer semantic head, tree filter, Instance-Aware
# Sampling (400 seeds, 5-D embedding, one-to-many supervision), 6-layer masked-attention decoder.
# Tree-weighted crop sampling: data.train.scene_repeats (scene -> repeats), see segmentanytreev2.make_repeats.
# bf16 autocast with fp32 losses; batch 8 (one crop per GPU) x accumulate 3 = 24 crops per optimizer step.
#
# Launch (8 GPUs):  bash scripts/train.sh <run name> configs/segmentanytreev2_forinstance_v3.py
# The launch values of the reported run are written into this file: epoch 200, loop 6, 32 loader workers,
# scene_repeats configs/repeats_trees_p10_max45.json and a voxel cap of 380,000 per crop. The reported run used
# 460,000 for its first 20 epochs and 380,000 from epoch 20 on (it was resumed at epoch 20 with the lower cap).
weight = None
resume = False
evaluate = True
test_only = False
seed = 42
deterministic = False
save_path = 'runs/train/base'
num_worker = 32
batch_size = 8  # 8 GPUs x 1 crop (A100-40GB holds one 650k-point crop in bf16)
batch_size_val = None
batch_size_test = None
epoch = 200
eval_epoch = 10
clip_grad = 1.0
sync_bn = True
enable_amp = True
amp_dtype = 'bfloat16'
empty_cache = False
empty_cache_per_epoch = False
find_unused_parameters = True
enable_wandb = False
wandb_project = 'nibio_train'
wandb_key = None
mix_prob = 0
param_dicts = [dict(keyword='block', lr=0.0003)]
hooks = [
    dict(type='CheckpointLoader'),
    dict(type='ModelHook'),
    dict(type='IterationTimer', warmup_iter=2),
    dict(type='InformationWriter'),
    dict(type='ModelEmaSwapIn', decay=0.999, warmup_steps=285),  # validation scores the EMA weights; checkpoints store the raw weights
    dict(type='SemSegEvaluator'),
    dict(type='InsSegEvaluator'),
    dict(type='ModelEmaSwapOut'),
    dict(type='CheckpointSaver', save_freq=20),
    dict(type='PreciseEvaluator', test_last=False)
]
train = dict(type='DefaultTrainer')
test = dict(type='SemSegTester', verbose=True)
accumulate_steps = 3  # 8 x 3 = 24 crops per optimizer step, as in the base configuration (6 GPUs x 4)
model = dict(
    type='PTV3WithDecoder',
    num_classes=3,
    backbone_out_channels=128,
    enable_isa=True,
    isa_embed_channels=5,
    isa_prepare_epoch=30,
    tree_semantic_ids=[1, 2],
    query_point_num=400,
    fp32_losses=True,
    backbone=dict(
        type='PT-v3m1',
        in_channels=3,
        order=('z', 'z-trans', 'hilbert', 'hilbert-trans'),
        stride=(4, 2, 2, 2),  # stage grids 0.1 / 0.4 / 0.8 / 1.6 / 3.2 m (base: 0.2 / 0.4 / ...)
        enc_depths=(3, 3, 3, 12, 3),
        enc_channels=(48, 96, 192, 384, 192),
        enc_num_head=(3, 6, 12, 24, 32),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        dec_depths=(2, 2, 2, 2),
        dec_channels=(128, 128, 256, 384),
        dec_num_head=(4, 8, 8, 16),
        dec_patch_size=(1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=False,
        upcast_softmax=False,
        cls_mode=False,
        pdnorm_bn=False,
        pdnorm_ln=False,
        pdnorm_decouple=True,
        pdnorm_adaptive=False,
        pdnorm_affine=True,
        pdnorm_conditions=('ScanNet', 'S3DIS', 'Structured3D')),
    decoder=dict(
        type='QueryInstAndSemDecoder',
        in_channels=128,
        d_model=128,
        num_classes=3,
        enable_semantic=False,
        return_point_logits=False,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        use_score_head=True,
        train_score_head=True,
        enable_instance=True,
        num_queries=400,
        inst_num_layers=6,
        inst_use_attn_mask=True),
    criteria=[
        dict(
            type='CrossEntropyLoss',
            loss_weight=0.5,
            weight=[1.0, 10.0, 2.0],
            ignore_index=-1),
        dict(
            type='LovaszLoss',
            mode='multiclass',
            loss_weight=0.5,
            ignore_index=-1)
    ],
    decoder_semantic_criteria=[
        dict(type='SemanticMaskBCELoss', ignore_index=-1, loss_weight=1.0)
    ],
    decoder_instance_criteria=dict(
        type='InstanceSetCriterion',
        loss_weights=dict(
            loss_cls=0.0, loss_dice=2.0, loss_focal=2.0, loss_score=0.5),
        matcher=dict(type='One2ManyMatcher'),
        aux_loss_weight=0.5,
        checkpoint_losses=True),
    decoder_loss_weight=1.0,
    freeze_backbone=False)
optimizer = dict(type='AdamW', lr=0.003, weight_decay=0.05)
scheduler = dict(
    type='OneCycleLR',
    max_lr=[0.003, 0.0003],
    pct_start=0.05,
    anneal_strategy='cos',
    div_factor=10.0,
    final_div_factor=1000.0)
dataset_type = 'DefaultDataset'
data_root = 'data/FOR-instanceV3'
data = dict(
    num_classes=3,
    ignore_index=-1,
    names=['ground', 'wood', 'leaf'],
    train=dict(
        type='DefaultDataset',
        split='train',
        data_root='data/FOR-instanceV3',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(
                type='CylinderCropSubsampling',
                radius=16.0,
                mode='random',
                num_points=650000,
                random_max_range=False),
            dict(type='LabelShift', offset=-1),
            dict(type='SkipEmptyScene', min_instances=2, check_points=True),
            dict(
                type='RandomRotate',
                angle=[-1, 1],
                axis='z',
                center=[0, 0, 0],
                p=0.5),
            dict(
                type='RandomRotate',
                angle=[-0.015625, 0.015625],
                axis='x',
                p=0.5),
            dict(
                type='RandomRotate',
                angle=[-0.015625, 0.015625],
                axis='y',
                p=0.5),
            dict(type='RandomScale', scale=[0.9, 1.1]),
            dict(type='RandomFlip', p=0.5),
            dict(
                type='GridSample',
                grid_size=0.1,
                hash_type='fnv',
                mode='train',
                return_grid_coord=True,
                keys=('coord', 'segment', 'instance')),
            dict(type='VoxelCap', max_points=380000),  # random voxel subsampling of the densest crops (A100-40GB memory)
            dict(type='ToTensor'),
            dict(
                type='Collect',
                keys=('coord', 'grid_coord', 'segment', 'instance',
                      'ratio_inspoint'),
                feat_keys=['coord'])
        ],
        test_mode=False,
        loop=6,
        scene_repeats='configs/repeats_trees_p10_max45.json'),
    val=dict(
        type='DefaultDataset',
        split='val',
        data_root='data/FOR-instanceV3',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(
                type='CylinderCropSubsampling',
                radius=16.0,
                num_points=650000,
                mode='center'),
            dict(type='LabelShift', offset=-1),
            dict(
                type='FilterBoundaryInstances',
                radius=16.0,
                border_margin=0.5,
                criterion='any',
                min_points_near_border=1,
                center_x=0.0,
                center_y=0.0,
                renumber=False),
            dict(
                type='GridSample',
                grid_size=0.1,
                hash_type='fnv',
                mode='train',
                return_grid_coord=True,
                keys=('coord', 'segment', 'instance')),
            dict(type='ToTensor'),
            dict(
                type='Collect',
                keys=('coord', 'grid_coord', 'segment', 'instance',
                      'ratio_inspoint'),
                feat_keys=['coord'])
        ],
        test_mode=False),
    test=dict(
        type='DefaultDataset',
        split='test',
        data_root='data/FOR-instanceV3',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(type='LabelShift', offset=-1),
            dict(
                type='CylinderCropSubsampling',
                radius=16.0,
                num_points=650000,
                mode='center')
        ],
        test_mode=True,
        test_cfg=dict(
            voxelize=dict(
                type='GridSample',
                grid_size=0.1,
                hash_type='fnv',
                mode='test',
                return_grid_coord=True,
                return_inverse=True,
                keys=('coord', 'segment')),
            crop=None,
            post_transform=[
                dict(type='ToTensor'),
                dict(
                    type='Collect',
                    keys=('coord', 'grid_coord', 'index', 'inverse'),
                    feat_keys=['coord'])
            ],
            aug_transform=[[{
                'type': 'RandomRotateTargetAngle',
                'angle': [0],
                'axis': 'z',
                'center': [0, 0, 0],
                'p': 1
            }]])))
