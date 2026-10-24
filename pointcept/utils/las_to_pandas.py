import os
import numpy as np
import pandas as pd
import laspy
import argparse

# Works with laspy 2.1.2

def las_to_pandas(las_file_path, csv_file_path=None):
    if not las_file_path.endswith(('.las', '.laz')):
        raise ValueError("Input file must be a .las or .laz file.")

    file_content = laspy.read(las_file_path)

    basic_dimensions = list(file_content.point_format.dimension_names)
    available_dimensions = [dim for dim in basic_dimensions if hasattr(file_content.points, dim.lower())]

    # Extract primary attributes
    basic_points = np.vstack([getattr(file_content.points, dim.lower()) for dim in available_dimensions]).T
    
    # Extract extra attributes
    extra_dimensions = list(set(file_content.point_format.extra_dimension_names) - set(available_dimensions))
    if extra_dimensions:
        extra_points = np.vstack([getattr(file_content.points, dim) for dim in extra_dimensions]).T
        all_points = np.hstack((basic_points, extra_points))
        all_columns = available_dimensions + extra_dimensions
    else:
        all_points = basic_points
        all_columns = available_dimensions

    # Convert to Pandas DataFrame
    points_df = pd.DataFrame(all_points, columns=all_columns)

    # Rename X, Y, Z columns to lowercase
    points_df.rename(columns={'X': 'x', 'Y': 'y', 'Z': 'z'}, inplace=True)

    # add to the data frame the semantic_seg and treeID columns and fill them with zeros if they are not present
    if 'semantic_seg' not in points_df.columns:
        points_df['semantic_seg'] = 1
    if 'treeID' not in points_df.columns:
        points_df['treeID'] = 1
        
    # Convert XYZ to float
    # for col in ['X', 'Y', 'Z']:
    for col in ['x', 'y', 'z']:
        if col in points_df.columns:
            points_df[col] = points_df[col].astype(float)

    # Normalize coordinates x, y, z
    min_values = {col: points_df[col].min() for col in ['x', 'y', 'z']}
    for col in ['x', 'y', 'z']:
        points_df[col] -= min_values[col]

    # Save CSV file
    if csv_file_path:
        points_df.to_csv(csv_file_path, index=False, header=True, sep=',')


    return points_df, min_values


def write_parameters_to_csv(csv_parameters_file_path, las_file_path, min_values):
    """ Writes min values to CSV, ensuring the correct format exists. """
    header = 'file_name,min_value_x,min_value_y,min_value_z\n'

    # Ensure file exists and has the correct header
    if not os.path.exists(csv_parameters_file_path):
        with open(csv_parameters_file_path, 'w') as f:
            f.write(header)
    else:
        with open(csv_parameters_file_path, 'r+') as f:
            lines = f.readlines()
            if len(lines) == 0 or lines[0].strip() != header.strip():
                f.seek(0)
                f.write(header)

    # Append new row
    with open(csv_parameters_file_path, 'a') as f:
        f.write(f'{las_file_path},{min_values["x"]},{min_values["y"]},{min_values["z"]}\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Convert LAS or LAZ files to pandas DataFrame.')
    parser.add_argument('-i', '--input_file', type=str, required=True, help='Path to the input LAS/LAZ file.')
    parser.add_argument('-o', '--output_file', type=str, help='Path to the output CSV file (optional).')
    parser.add_argument('-p', '--param_file', type=str, required=True, help='Path to the CSV parameters file.')
    args = parser.parse_args()

    # Run conversion (writes points CSV if --output_file is provided)
    _, min_values = las_to_pandas(args.input_file, args.output_file)

    # Log minima to the parameters CSV
    write_parameters_to_csv(args.param_file, args.input_file, min_values)

