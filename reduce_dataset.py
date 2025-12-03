#!/usr/bin/env python3
"""
Dataset Reduction Script
Reduces a large password dataset to 11,000 samples with balanced class distribution.
"""

import pandas as pd
import sys
from pathlib import Path

def reduce_dataset(input_file, output_file="reduced_dataset.csv", target_size=11000):
    """
    Reduce dataset to target size while maintaining class balance.
    
    Args:
        input_file: Path to input CSV file
        output_file: Path to output CSV file
        target_size: Target number of samples (default: 11000)
    """
    
    print(f"Loading dataset from: {input_file}")
    
    # Load the dataset
    try:
        df = pd.read_csv(input_file, header=None, names=['password', 'strength'])
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return False
    
    print(f"Original dataset size: {len(df)} passwords")
    
    # Check class distribution
    class_counts = df['strength'].value_counts().sort_index()
    print(f"Original class distribution:")
    for strength, count in class_counts.items():
        print(f"  Class {strength}: {count} passwords ({count/len(df)*100:.1f}%)")
    
    # Calculate samples per class for balanced distribution
    samples_per_class = target_size // len(class_counts)
    remainder = target_size % len(class_counts)
    
    print(f"\nTarget: {target_size} passwords")
    print(f"Samples per class: {samples_per_class}")
    
    # Sample from each class
    reduced_dfs = []
    
    for i, (strength_class, group) in enumerate(df.groupby('strength')):
        # Add one extra sample to first classes if there's remainder
        class_target = samples_per_class + (1 if i < remainder else 0)
        
        if len(group) >= class_target:
            # Random sample if we have enough data
            sampled = group.sample(n=class_target, random_state=42)
        else:
            # Take all available if not enough data
            sampled = group
            print(f"Warning: Class {strength_class} only has {len(group)} samples, taking all")
        
        reduced_dfs.append(sampled)
        print(f"Class {strength_class}: {len(sampled)} samples selected")
    
    # Combine and shuffle
    reduced_df = pd.concat(reduced_dfs, ignore_index=True)
    reduced_df = reduced_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save reduced dataset
    reduced_df.to_csv(output_file, index=False, header=False)
    
    print(f"\nReduced dataset saved to: {output_file}")
    print(f"Final size: {len(reduced_df)} passwords")
    
    # Show final distribution
    final_counts = reduced_df['strength'].value_counts().sort_index()
    print(f"Final class distribution:")
    for strength, count in final_counts.items():
        print(f"  Class {strength}: {count} passwords ({count/len(reduced_df)*100:.1f}%)")
    
    return True

def main():
    if len(sys.argv) < 2:
        print("Usage: python reduce_dataset.py <input_file> [output_file] [target_size]")
        print("Example: python reduce_dataset.py large_dataset.csv reduced_11k.csv 11000")
        return
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "reduced_dataset.csv"
    target_size = int(sys.argv[3]) if len(sys.argv) > 3 else 11000
    
    if not Path(input_file).exists():
        print(f"Error: Input file '{input_file}' not found!")
        return
    
    success = reduce_dataset(input_file, output_file, target_size)
    
    if success:
        print(f"\n✅ Dataset reduction completed successfully!")
        print(f"You can now train with: python train_model.py {output_file}")
    else:
        print("❌ Dataset reduction failed!")

if __name__ == "__main__":
    main()