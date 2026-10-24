"""
Preprocessing Script for Tree Segmentation Dataset

This script reads .ply files with semantic_seg and treeID labels and saves .npy files for use with DefaultDataset.

Author: Maciej Wielgosz
"""

import os
import glob
import argparse
import numpy as np
from pointcept.utils.plyutils import read_ply
import shutil
import random

IGNORE_INDEX = -1


def process_scene(ply_path, output_dir):
    # Get scene name (without extension)
    scene_name = os.path.splitext(os.path.basename(ply_path))[0]
    scene_out_dir = os.path.join(output_dir, scene_name)
    os.makedirs(scene_out_dir, exist_ok=True)

    print(f'Processing scene: {scene_name}')
    print(f'  Input file: {ply_path}')
    print(f'  Output dir: {scene_out_dir}')

    # Read ply file robustly (handle both binary and ASCII)
    try:
        pcd = read_ply(ply_path)
    except ValueError as e:
        print(f"  Warning: {ply_path} could not be read as binary. Trying ASCII mode...")
        # Try to read as ASCII using numpy/genfromtxt fallback
        try:
            with open(ply_path, 'r') as f:
                header = []
                while True:
                    line = f.readline()
                    header.append(line)
                    if line.strip() == 'end_header':
                        break
                # Find column names from header
                property_names = []
                for h in header:
                    if h.startswith('property'):
                        property_names.append(h.split()[-1].strip())
                # Read the rest as data
                data = np.genfromtxt(f, dtype=None, names=property_names, encoding=None)
                pcd = {k: data[k] for k in data.dtype.names}
                print(f'  Loaded ASCII ply with keys: {list(pcd.keys())}')
        except Exception as e2:
            print(f"  Error: Could not read {ply_path} as ASCII either. Skipping. Error: {e2}")
            return
    if isinstance(pcd, dict):
        print(f'  Loaded keys from ply: {list(pcd.keys())}')
    else:
        print(f'  Loaded ply as type: {type(pcd)}, shape: {getattr(pcd, "shape", "N/A")}')
    coords = np.vstack((pcd['x'], pcd['y'], pcd['z'])).astype(np.float32).T
    print(f'  coords shape: {coords.shape}')

    # Labels
    semantic_seg = pcd['semantic_seg'].astype(np.int32)
    print(f'  semantic_seg shape: {semantic_seg.shape}, unique values: {np.unique(semantic_seg)}')
    tree_id = pcd['treeID'].astype(np.int32)
    print(f'  tree_id shape: {tree_id.shape}, unique values: {np.unique(tree_id)}')

    # Optionally shift coords to positive
    coords -= np.min(coords, axis=0)
    print(f'  Shifted coords min: {np.min(coords, axis=0)}, max: {np.max(coords, axis=0)}')

    # Save as .npy files (no color, no normal)
    np.save(os.path.join(scene_out_dir, 'coord.npy'), coords)
    print(f'  Saved coord.npy')
    np.save(os.path.join(scene_out_dir, 'segment.npy'), semantic_seg)
    print(f'  Saved segment.npy')
    np.save(os.path.join(scene_out_dir, 'instance.npy'), tree_id)
    print(f'  Saved instance.npy')
    print(f'  Scene {scene_name} processed.\n')


def split_dataset(output_dir, seed=42):
    random.seed(seed)
    scene_dirs = [d for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d)) and d not in ['train', 'val', 'test']]
    scene_dirs.sort()  # for reproducibility

    n = len(scene_dirs)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    n_test = n - n_train - n_val

    random.shuffle(scene_dirs)
    train_scenes = scene_dirs[:n_train]
    val_scenes = scene_dirs[n_train:n_train + n_val]
    test_scenes = scene_dirs[n_train + n_val:]

    for split_name, split_scenes in zip(['train', 'val', 'test'], [train_scenes, val_scenes, test_scenes]):
        split_dir = os.path.join(output_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        for scene in split_scenes:
            src = os.path.join(output_dir, scene)
            dst = os.path.join(split_dir, scene)
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.move(src, dst)
        print(f"Moved {len(split_scenes)} scenes to {split_name}/")


def main():
    parser = argparse.ArgumentParser(description='Preprocess tree segmentation .ply files for DefaultDataset')
    parser.add_argument('--input_dir', required=True, help='Directory with .ply files')
    parser.add_argument('--output_dir', required=True, help='Output directory for processed data')
    parser.add_argument('--num_workers', type=int, default=128, help='Number of parallel workers')
    args = parser.parse_args()

    ply_files = glob.glob(os.path.join(args.input_dir, '*.ply'))
    print(f'Found {len(ply_files)} .ply files.')

    from joblib import Parallel, delayed
    from tqdm import tqdm
    Parallel(n_jobs=args.num_workers)(delayed(process_scene)(ply_path, args.output_dir) for ply_path in tqdm(ply_files, desc='Processing scenes'))
    print('Done.')

    # Split into train/val/test
    split_dataset(args.output_dir)


if __name__ == '__main__':
    main()


# python3 pointcept/datasets/preprocessing/for_instance_dataset_ver_2/preprocess_for_instance_dataset_ver_2.py --input_dir ForInstanceDatasetVer2 --output_dir ForInstanceDatasetVer2_output