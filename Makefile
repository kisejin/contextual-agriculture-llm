# =============================================================================
# Makefile for Research Project
# =============================================================================

.PHONY: help install setup clean test train evaluate format lint run \
        conda-env conda-update conda-export jupyter

# Default target
help:
	@echo "=============================================="
	@echo "  Available Commands"
	@echo "=============================================="
	@echo ""
	@echo "Environment Setup:"
	@echo "  make conda-env     - Create conda environment from init_env/environment.yaml"
	@echo "  make conda-update  - Update conda environment"
	@echo "  make conda-export  - Export current conda environment"
	@echo "  make install       - Install pip dependencies from requirements.txt"
	@echo "  make setup         - Set up project with Python venv"
	@echo ""
	@echo "Development:"
	@echo "  make run           - Run main script"
	@echo "  make train         - Train the model"
	@echo "  make evaluate      - Evaluate the model"
	@echo "  make test          - Run tests"
	@echo "  make jupyter       - Start Jupyter Lab"
	@echo ""
	@echo "Code Quality:"
	@echo "  make format        - Format code with black and isort"
	@echo "  make lint          - Lint code with flake8 and pylint"
	@echo ""
	@echo "Utilities:"
	@echo "  make clean         - Clean temporary files"
	@echo ""

# =============================================================================
# Environment Setup
# =============================================================================

# Create conda environment
conda-env:
	@echo "Creating conda environment from init_env/environment.yaml..."
	conda env create -f init_env/environment.yaml
	@echo ""
	@echo "=============================================="
	@echo "Environment created successfully!"
	@echo "Activate it with: conda activate torch311"
	@echo "=============================================="

# Update conda environment
conda-update:
	@echo "Updating conda environment..."
	conda env update -f init_env/environment.yaml --prune

# Export conda environment
conda-export:
	@echo "Exporting conda environment..."
	conda env export --no-builds | grep -v "^prefix:" > init_env/environment.yaml
	@echo "Environment exported to init_env/environment.yaml"

# Install pip dependencies
install:
	pip install -r requirements.txt

# Setup project with Python venv
setup:
	python -m venv venv
	@echo "Virtual environment created."
	@echo "Activate it with: source venv/bin/activate"
	@echo "Then run: pip install -r requirements.txt"

# =============================================================================
# Development
# =============================================================================

# Run main script
run:
	python src/main.py

# Train model
train:
	python src/train.py

# Evaluate model (legacy placeholder)
evaluate_legacy:
	python src/evaluate.py

# Run tests
test:
	pytest test/ -v --tb=short

# Start Jupyter Lab
jupyter:
	jupyter lab --notebook-dir=notebook

# =============================================================================
# Code Quality
# =============================================================================

# Format code
format:
	black src/ utils/ dataloader/ model/ test/
	isort src/ utils/ dataloader/ model/ test/

# Lint code
lint:
	flake8 src/ utils/ dataloader/ model/ test/
	pylint src/ utils/ dataloader/ model/ test/ --exit-zero

# =============================================================================
# Utilities

# baseline, cot, fewshot, plan_solve, decompose, self_critique, rubric, negative 
gen_ans:
	python -m src.generate_answers \
	--provider vllm \
	--model "Qwen/Qwen3-4B-Thinking-2507" \
	--csv_path data/final_qa_5region_vn_prompt_cot.csv \
	--prompt_approach "cot" \
	--rerun_all

evaluate:
	python -m src.evaluation all \
	--data_path data/final_qa_5region_vn_prompt_cot.csv \
	--model "openai/gpt-oss-20b" \
	--data_size -1 \
	--rerun_all

# =============================================================================

# Clean temporary files
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache 2>/dev/null || true
	rm -rf .coverage 2>/dev/null || true
	rm -rf htmlcov 2>/dev/null || true
	rm -rf .mypy_cache 2>/dev/null || true
	@echo "Cleaned temporary files"
