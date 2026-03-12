"""Counts and balances text files in the romance and non_romance data directories."""

import os
import random


def count_texts_in_dir(dir_path):
    """Count the number of .txt files in a directory.

    Args:
        dir_path: Path to the directory.

    Returns:
        Integer count of .txt files, or 0 if the path is invalid.
    """
    if not os.path.exists(dir_path):
        print(f"Directory {dir_path} does not exist.")
        return 0
    if not os.path.isdir(dir_path):
        print(f"Path {dir_path} is not a directory.")
        return 0
    count = sum(1 for fname in os.listdir(dir_path) if fname.endswith('.txt'))
    return count


def sample_files_in_dir(dir_path, sample_size=1800):
    """Downsample a directory to exactly sample_size .txt files by deleting extras.

    If the directory already contains sample_size or fewer files, no action is taken.

    Args:
        dir_path: Path to the directory to downsample.
        sample_size: Target number of .txt files to retain.
    """
    if not os.path.exists(dir_path):
        print(f"Directory {dir_path} does not exist.")
        return
    if not os.path.isdir(dir_path):
        print(f"Path {dir_path} is not a directory.")
        return
    all_files = [fname for fname in os.listdir(dir_path) if fname.endswith('.txt')]
    if len(all_files) <= sample_size:
        print(f"Directory {dir_path} has {len(all_files)} files, which is within the sample size of {sample_size}. No sampling needed.")
        return
    sampled_files = set(random.sample(all_files, sample_size))
    for fname in all_files:
        if fname not in sampled_files:
            os.remove(os.path.join(dir_path, fname))
    print(f"Sampled down to {sample_size} files in directory {dir_path}.")


if __name__ == "__main__":
    romance_count = count_texts_in_dir("romance/")
    non_romance_count = count_texts_in_dir("non_romance/")

    print(f"Number of romance files: {romance_count}")
    print(f"Number of non-romance files: {non_romance_count}")

    romance_count = count_texts_in_dir("romance/")
    non_romance_count = count_texts_in_dir("non_romance/")

    print(f"Number of romance files: {romance_count}")
    print(f"Number of non-romance files: {non_romance_count}")
