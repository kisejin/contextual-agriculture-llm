#!/bin/bash

# =============================================================================
# Quick Environment Setup Script
# Usage: bash init_env/setup.sh
# =============================================================================

set -e

GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${BLUE}=============================================="
echo "  Environment Setup Script"
echo -e "==============================================${NC}"
echo ""

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    echo -e "${YELLOW}[WARNING] Conda is not installed or not in PATH${NC}"
    echo "Please install Miniconda or Anaconda first:"
    echo "  https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# Check if environment already exists
if conda env list | grep -q "torch311"; then
    echo -e "${YELLOW}[WARNING] Environment 'torch311' already exists${NC}"
    read -p "Do you want to update it? (y/N): " UPDATE
    if [[ $UPDATE =~ ^[Yy]$ ]]; then
        echo -e "${BLUE}[INFO] Updating environment...${NC}"
        conda env update -f init_env/environment.yaml --prune
    else
        echo "Skipping environment creation."
    fi
else
    echo -e "${BLUE}[INFO] Creating conda environment...${NC}"
    conda env create -f init_env/environment.yaml
fi

echo ""
echo -e "${GREEN}=============================================="
echo "  Setup Complete!"
echo -e "==============================================${NC}"
echo ""
echo "To activate the environment, run:"
echo "  conda activate torch311"
echo ""
echo "To verify the installation, run:"
echo "  python -c \"import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')\""
echo ""
