# Environment Setup

This folder contains the conda environment configuration file for reproducing the research environment.

## Prerequisites

- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or [Anaconda](https://www.anaconda.com/products/distribution) installed
- CUDA 12.4 compatible GPU (for GPU acceleration)
- NVIDIA drivers installed

## Quick Setup

### 1. Create the Conda Environment

From the project root directory, run:

conda env create -f init_env/environment.yamlOr using the Makefile:

make conda-env### 2. Activate the Environment

conda activate torch311### 3. Verify Installation

# Check Python version
python --version

# Check PyTorch and CUDA
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA version: {torch.version.cuda}')"
python -c "import torch; print(f'GPU count: {torch.cuda.device_count()}')"

# Check Transformers
python -c "import transformers; print(f'Transformers version: {transformers.__version__}')"## Environment Details

| Component | Version |
|-----------|---------|
| Python | 3.11 |
| PyTorch | 2.0+ |
| CUDA | 12.4 |
| Transformers | 4.30+ |

### Key Libraries Included

- **Deep Learning**: PyTorch, PyTorch Lightning, Transformers, PEFT
- **NLP**: LangChain, OpenAI, Sentence-Transformers
- **Data Science**: NumPy, Pandas, Scikit-learn, SciPy
- **Visualization**: Matplotlib, Seaborn
- **Experiment Tracking**: WandB, TensorBoard
- **Development**: Jupyter Lab, IPython

## Troubleshooting

### CUDA Issues

If you encounter CUDA-related errors:

1. Verify your NVIDIA driver and CUDA version:
   nvidia-smi
   nvcc --version
   2. Make sure you have CUDA 12.x installed. If you have a different CUDA version, modify the `pytorch-cuda` version in `environment.yaml`.

3. For CUDA 11.8:
   - pytorch-cuda=11.8
   ### Installation Timeout or Slow

Try using mamba (faster conda alternative):

# Install mamba
conda install -n base -c conda-forge mamba

# Use mamba to create environment
mamba env create -f init_env/environment.yaml### Conflicting Dependencies

If you encounter dependency conflicts:

1. Create a minimal environment first:
   conda create -n torch311 python=3.11
   conda activate torch311
   2. Install PyTorch manually:
   conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia
   3. Install remaining packages:
   pip install -r requirements.txt
   ### flash-attn Installation Issues

`flash-attn` requires specific setup:

# Make sure you have CUDA toolkit installed
pip install flash-attn --no-build-isolation## Updating the Environment

### Adding New Packages

1. Activate the environment:
   conda activate torch311
   2. Install the package:
   pip install <package-name>
   # or
   conda install <package-name>
   3. Update the environment file:
   make conda-export
   ### Updating All Packages

make conda-update## CPU-Only Installation

For systems without NVIDIA GPU, modify `environment.yaml`:

dependencies:
  # Remove pytorch-cuda line and use:
  - pytorch
  - torchvision
  - torchaudio
  - cpuonlyOr install manually:

conda install pytorch torchvision torchaudio cpuonly -c pytorch## Notes

- The environment name is `torch311` (Python 3.11 with PyTorch)
- You can rename the environment by changing the `name` field in `environment.yaml`
- Some packages like `flash-attn` and `bitsandbytes` require specific CUDA/compiler setups
- For production deployments, consider pinning exact versions

## Support

If you encounter issues:

1. Check the [PyTorch installation guide](https://pytorch.org/get-started/locally/)
2. Check the [Conda documentation](https://docs.conda.io/)
3. Open an issue in the project repository
