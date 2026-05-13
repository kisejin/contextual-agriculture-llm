#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Main entry point for the project.
"""

import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def main():
    """Main function."""
    print("Hello from the research project!")
    print(f"Project root: {PROJECT_ROOT}")


if __name__ == "__main__":
    main()
