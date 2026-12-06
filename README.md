# ECS 171 Shared Project: Fashion-MNIST Classification & MLP Study

[![Open In Colab](https://google.com)](https://google.com[YOUR_USERNAME]/[YOUR_REPO_NAME]/blob/main/ECS_171_Shared_Project.ipynb)

## Project Overview
This repository contains our implementation and experimental study on the **Fashion-MNIST** dataset (60,000 training images and 10,000 test images across 10 apparel classes) using a 4-hidden-layer Multi-Layer Perceptron (`784 → 256 → 128 → 64 → 32 → 10`) in PyTorch.

The notebook covers:
1. **Exploratory Data Analysis & Preprocessing:** Verifies data integrity, applies dataset-wide z-score normalization, and creates a stratified 80/20 train/validation split (48,000 train / 12,000 validation).
2. **2×2 Architecture Ablation Study (Models A–D):** Evaluates the impact of **Xavier weight initialization** and **Batch Normalization (`BatchNorm1d`)** across four model variants.
3. **Hyperparameter Tuning:** Uses log-uniform random search across 8 trials to tune optimizer (`SGD` with momentum vs. `Adam`), learning rate (`lr`), and L2 weight decay (`weight_decay`).
4. **Full Retraining & Error Analysis:** Retrains the best configuration (**Model D**) on all 60,000 training images with a `StepLR` learning rate scheduler and evaluates test accuracy, per-class Precision/Recall/F1-scores, and garment-family confusion matrices.
5. **Interactive MLP Visualizer:** Runs a local Flask web app allowing users to draw or upload images and inspect layer-by-layer forward-pass activations.

---

## Dependencies
The code was developed in **Python 3.10+** and tested in **Google Colab**.

* `torch` & `torchvision` — Model architecture, training loops, learning rate scheduling, and Fashion-MNIST dataset loading
* `numpy` & `pandas` — Numerical operations, array indexing, and dataset distribution tables
* `scikit-learn` — Stratified train/validation splitting, classification report, and confusion matrix metrics
* `matplotlib` & `seaborn` — EDA plots, weight/activation histograms, training curves, and confusion matrix heatmaps
* `flask` & `pillow` — Interactive local web interface and image preprocessing

---

## Setup Instructions

### Option 1: Google Colab (Recommended)
1. Open `ECS_171_Shared_Project.ipynb` in [Google Colab](https://google.com) (or click the **Open In Colab** badge at the top of this file).
2. *(Optional)* Enable GPU acceleration via **Runtime > Change runtime type > T4 GPU**.
3. Run the notebook cells directly; all required libraries except `flask` are pre-installed in Colab (`flask` is installed automatically by the demo cell).

### Option 2: Local Environment
1. **Clone the repository:**
   ```bash
   git clone https://github.com[YOUR_USERNAME]/[YOUR_REPO_NAME].git
   cd [YOUR_REPO_NAME]
   ```
2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install torch torchvision numpy pandas scikit-learn matplotlib seaborn flask pillow jupyter
   ```
3. **Open the notebook:**
   ```bash
   jupyter notebook ECS_171_Shared_Project.ipynb
   ```

---

## How to Execute & Reproduce Major Results

All random seeds (`random_state=42`, `torch.manual_seed(42)`, `random.seed(42)`) are fixed in the notebook so executing the cells in order reproduces all reported figures and metrics:

1. **Load & Preprocess Data (Cells 1–10):** Run the imports, Fashion-MNIST download, z-score normalization, EDA plots, and stratified `DataLoader` setup (`batch_size=64`).
2. **Verify Initialization & BatchNorm (Cells 11–16):** Run the `MLP` class definition and hook-based distribution checks to reproduce the initial weight and BatchNorm activation histograms.
3. **Reproduce the 2×2 Ablation Study (Cell 17):** Execute the `train_and_validate` experiment loop to train **Models A, B, C, and D** for 10 epochs (`SGD`, `lr=0.005`) and generate the validation loss/accuracy comparison plots (`83.67%` → `88.14%` peak validation accuracy).
4. **Reproduce Hyperparameter Tuning (Cell 18):** Execute the 8-trial log-uniform random search cell to identify the top configuration (`SGD` with `momentum=0.9`, `lr=0.0183`, `weight_decay=0.000102`, achieving `89.55%` validation accuracy).
5. **Reproduce Final Test Evaluation (Cell 19):** Execute the final training cell to retrain **Model D** from scratch on the full **60,000-image training set** for **15 epochs** with `StepLR` (`step_size=5`, `gamma=0.5`), reproducing the **89.09% test accuracy**, per-class classification report, and garment-family error breakdown.
6. **Launch Interactive Demo (Cells 20–22, Optional):** Run the Flask cells to start the local web app on port `5016`. *(If running locally outside Colab, remove `output.serve_kernel_port_as_window(5016)` and open `http://127.0.0.1:5016` in your browser.)*
