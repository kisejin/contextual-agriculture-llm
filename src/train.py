#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Training script.
"""

import argparse
from pathlib import Path


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Training script")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/checkpoints",
        help="Output directory for checkpoints",
    )
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    print(f"Training with config: {args.config}")
    print(f"Output directory: {args.output_dir}")
    
    # TODO: Implement training logic
    print("Training not yet implemented.")


if __name__ == "__main__":
    main()
