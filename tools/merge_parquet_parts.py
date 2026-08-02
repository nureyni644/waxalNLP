"""Merge parquet part files into a single valid Parquet file.

Usage:
    python tools/merge_parquet_parts.py /path/to/output.parquet
or:
    python tools/merge_parquet_parts.py /path/to/output.parquet --parts-dir /path/to/output.parquet.parts
"""
import argparse
import os
import sys

import polars as pl

def reads_parquet_parts(parts_dir: str) -> pl.DataFrame:
    """Reads all Parquet part files in the specified directory and returns a single DataFrame."""
    part_files = sorted(
        f for f in os.listdir(parts_dir) if f.endswith(".parquet")
    )
    if not part_files:
        raise ValueError(f"No Parquet part files found in {parts_dir}")
    
    dfs = [pl.read_parquet(os.path.join(parts_dir, part_file)) for part_file in part_files]
    for df in dfs:
        print(f" {df.head(1)}")
    # concatenate all DataFrames into a single DataFrame
    merged_df = pl.concat(dfs, rechunk=True)
    # save the merged DataFrame to a single Parquet file
    file = os.path.join('data','wol_tts_train.parquet')
    merged_df.write_parquet(file)
    return merged_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts_dir", help="Directory containing parquet part files")
    args = parser.parse_args()

    df = reads_parquet_parts(args.parts_dir)
    print(f"Merged DataFrame shape: {df.shape}")
    print(df.head(5))
