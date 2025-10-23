#!/usr/bin/env python3
"""
Extract and organize DeepRacer tar files into analysis-ready structure

This script takes tar.gz files (training, evaluation, and model) and extracts
them into the proper directory structure for analysis.

Usage:
    python extract_model.py <model_name>
    python extract_model.py <model_name> --source-dir /path/to/tars
    python extract_model.py <model_name> --target-dir /custom/logs/path

Example:
    python extract_model.py Herbie
    python extract_model.py MyModel --source-dir ~/Downloads
"""

import os
import sys
import tarfile
import glob
import argparse
from pathlib import Path
import shutil


def find_tar_files(source_dir, model_name):
    """
    Find training, evaluation, and model tar files for a given model.

    Args:
        source_dir: Directory to search for tar files
        model_name: Name of the model (used as prefix in tar filenames)

    Returns:
        dict with 'training', 'evaluation', and 'model' keys pointing to tar file paths
    """
    tar_files = {
        'training': None,
        'evaluation': None,
        'model': None
    }

    # Search for tar files matching the pattern
    patterns = {
        'training': f"{model_name}*training*.tar.gz",
        'evaluation': f"{model_name}*eval*.tar.gz",
        'model': f"{model_name}*model*.tar.gz"
    }

    for tar_type, pattern in patterns.items():
        matches = glob.glob(os.path.join(source_dir, pattern))
        if matches:
            tar_files[tar_type] = matches[0]  # Take the first match
            print(f"Found {tar_type}: {os.path.basename(tar_files[tar_type])}")
        else:
            print(f"Warning: No {tar_type} tar file found matching '{pattern}'")

    return tar_files


def extract_tar(tar_path, extract_to):
    """
    Extract a tar.gz file to the specified directory.

    Args:
        tar_path: Path to the tar.gz file
        extract_to: Directory to extract to
    """
    print(f"  Extracting {os.path.basename(tar_path)}...")
    try:
        with tarfile.open(tar_path, 'r:gz') as tar:
            tar.extractall(path=extract_to)
        print(f"  ✓ Extracted successfully")
        return True
    except Exception as e:
        print(f"  ✗ Error extracting: {e}")
        return False


def organize_extracted_files(model_dir):
    """
    Organize extracted files into the proper structure.
    The tar files may extract into a subdirectory with UUID name.
    This function moves files to the correct locations.

    Args:
        model_dir: Base directory for the model
    """
    print("\nOrganizing directory structure...")

    # Look for UUID-like directories
    subdirs = [d for d in os.listdir(model_dir)
               if os.path.isdir(os.path.join(model_dir, d)) and len(d) > 30]

    if subdirs:
        # Found a UUID directory, move its contents up
        uuid_dir = os.path.join(model_dir, subdirs[0])
        print(f"  Found nested directory: {subdirs[0]}")

        for item in os.listdir(uuid_dir):
            src = os.path.join(uuid_dir, item)
            dst = os.path.join(model_dir, item)

            # If destination exists and is a directory, merge contents
            if os.path.exists(dst) and os.path.isdir(dst) and os.path.isdir(src):
                print(f"  Merging {item}/")
                for sub_item in os.listdir(src):
                    shutil.move(os.path.join(src, sub_item), dst)
            else:
                print(f"  Moving {item}")
                shutil.move(src, dst)

        # Remove empty UUID directory
        os.rmdir(uuid_dir)
        print(f"  ✓ Cleaned up nested directory")

    # Ensure model_metadata.json is in model/ directory if it exists
    metadata_file = os.path.join(model_dir, 'model_metadata.json')
    model_subdir = os.path.join(model_dir, 'model')

    if os.path.exists(metadata_file) and not os.path.exists(os.path.join(model_subdir, 'model_metadata.json')):
        os.makedirs(model_subdir, exist_ok=True)
        shutil.copy(metadata_file, model_subdir)
        print(f"  ✓ Copied model_metadata.json to model/ directory")


def verify_structure(model_dir):
    """
    Verify that the extracted structure is correct.

    Args:
        model_dir: Base directory for the model

    Returns:
        bool: True if structure is valid
    """
    print("\nVerifying directory structure...")

    required_paths = [
        'logs/training',
        'sim-trace/training',
        'metrics'
    ]

    optional_paths = [
        'logs/evaluation',
        'sim-trace/evaluation',
        'model',
        'agent'
    ]

    all_good = True

    # Check required paths
    for path in required_paths:
        full_path = os.path.join(model_dir, path)
        if os.path.exists(full_path):
            print(f"  ✓ {path}")
        else:
            print(f"  ✗ Missing required: {path}")
            all_good = False

    # Check optional paths
    for path in optional_paths:
        full_path = os.path.join(model_dir, path)
        if os.path.exists(full_path):
            print(f"  ✓ {path} (optional)")

    # Check for robomaker logs
    training_logs_dir = os.path.join(model_dir, 'logs', 'training')
    if os.path.exists(training_logs_dir):
        robomaker_logs = [f for f in os.listdir(training_logs_dir) if 'robomaker' in f]
        if robomaker_logs:
            print(f"  ✓ Found robomaker log: {robomaker_logs[0]}")
        else:
            print(f"  ! No robomaker logs found in logs/training/")

    return all_good


def extract_model(model_name, source_dir='.', target_base_dir='logs'):
    """
    Main function to extract and organize a model's tar files.

    Args:
        model_name: Name of the model
        source_dir: Directory containing the tar files (default: current directory)
        target_base_dir: Base directory for logs (default: 'logs')

    Returns:
        str: Path to the created model directory
    """
    print("="*60)
    print(f"DeepRacer Model Extraction Tool")
    print("="*60)
    print(f"\nModel Name: {model_name}")
    print(f"Source Directory: {os.path.abspath(source_dir)}")
    print(f"Target Base Directory: {target_base_dir}\n")

    # Find tar files
    print("Searching for tar files...")
    tar_files = find_tar_files(source_dir, model_name)

    found_files = [v for v in tar_files.values() if v is not None]
    if not found_files:
        print("\n✗ Error: No tar files found!")
        print(f"  Looking for files matching: {model_name}*.tar.gz")
        print(f"  In directory: {os.path.abspath(source_dir)}")
        return None

    print(f"\nFound {len(found_files)} tar file(s)")

    # Create target directory
    model_dir = os.path.join(target_base_dir, model_name)
    os.makedirs(model_dir, exist_ok=True)
    print(f"\nTarget directory: {os.path.abspath(model_dir)}")

    # Extract each tar file
    print("\nExtracting tar files...")
    for tar_type, tar_path in tar_files.items():
        if tar_path:
            extract_tar(tar_path, model_dir)

    # Organize the directory structure
    organize_extracted_files(model_dir)

    # Verify the structure
    if verify_structure(model_dir):
        print("\n" + "="*60)
        print("✓ Extraction complete!")
        print("="*60)
        print(f"\nModel directory ready at: {os.path.abspath(model_dir)}")
        print(f"\nTo analyze this model, update local_analysis.py:")
        print(f"  MODEL_NAME = '{model_name}'")
        print(f"  MODEL_FOLDER = '{model_dir}'")
        print(f"\nThen run: uv run python local_analysis.py")
        return model_dir
    else:
        print("\n" + "="*60)
        print("! Extraction completed with warnings")
        print("="*60)
        print(f"\nModel directory created at: {os.path.abspath(model_dir)}")
        print("Some expected directories are missing. The analysis may not work completely.")
        return model_dir


def main():
    parser = argparse.ArgumentParser(
        description='Extract and organize DeepRacer tar files for analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  %(prog)s Herbie
  %(prog)s MyModel --source-dir ~/Downloads
  %(prog)s TestModel --source-dir . --target-dir /custom/logs
        '''
    )

    parser.add_argument('model_name',
                        help='Name of the model (used to find tar files)')
    parser.add_argument('--source-dir', '-s',
                        default='.',
                        help='Directory containing tar files (default: current directory)')
    parser.add_argument('--target-dir', '-t',
                        default='logs',
                        help='Target base directory for extraction (default: logs)')
    parser.add_argument('--list', '-l',
                        action='store_true',
                        help='List tar files without extracting')

    args = parser.parse_args()

    if args.list:
        print(f"Searching for {args.model_name} tar files in {args.source_dir}...")
        tar_files = find_tar_files(args.source_dir, args.model_name)
        found = [v for v in tar_files.values() if v]
        if found:
            print(f"\nFound {len(found)} file(s):")
            for f in found:
                print(f"  - {f}")
        else:
            print("\nNo tar files found.")
        return

    result = extract_model(args.model_name, args.source_dir, args.target_dir)

    if result is None:
        sys.exit(1)


if __name__ == '__main__':
    main()
