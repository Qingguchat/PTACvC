# PTACvC

PyTorch implementation of **Prompt-Target-Driven Adaptive Cross-View Calibration for Deep Multi-View Clustering**.

## Overview

PTACvC clusters samples observed across multiple aligned views. It calibrates each non-anchor representation toward a sample-specific target before fusing the views for clustering.

- **Representation learning.** A separate autoencoder for each view learns a latent representation and generates a local prompt from that representation.
- **Adaptive cross-view calibration.** By default, the view with the highest silhouette score after per-view K-means becomes the anchor. The model averages the anchor's detached latent representation and each non-anchor view's local prompt to form a calibration target. A learned scalar gate controls how far each sample's representation moves toward its target.
- **Kernel-based clustering.** The clustering head uses the anchor input concatenated with the calibrated non-anchor representations. The joint objective combines reconstruction, prompt guidance, and a kernel-based clustering loss. The training script also supports an optional reconstruction-only pretraining stage.

## Requirements

- Python 3.12
- PyTorch, NumPy, SciPy, and scikit-learn

```bash
python -m pip install torch numpy scipy scikit-learn
```

## Usage

Run the commands from the directory containing this README and `train.py`. The example uses `data/Wikipedia.mat`, which contains 2,866 samples, two aligned views with 128 and 10 features, and 10 classes. The view matrices are stored in the MATLAB cell array `X`, with class labels in `y`. If the file is stored elsewhere, pass its path with `--dataset`.

### Train the model

```bash
python train.py --dataset data/Wikipedia.mat --device cuda --output runs/wikipedia.pth
```

The default Wikipedia configuration uses 0 pretraining epochs, 100 joint training epochs, a batch size of 256, a learning rate of 0.0003, and seed 5. It uses a latent dimension of 128, a local guidance weight of 0.4, and the original feature scales (`--normalization none`). The anchor uses silhouette selection with a sample limit of 5,000, and evaluation runs at epoch 100 (`--eval-interval 100`). The script infers the number of clusters from the distinct labels and saves the final model and its configuration at the specified output path. CUDA requires a CUDA-enabled PyTorch installation. To run on a CPU, use `--device cpu`.

### Evaluate a checkpoint

```bash
python test.py --checkpoint runs/wikipedia.pth --device cuda
```

Evaluation uses the dataset path saved in the checkpoint. Pass `--dataset` if the file has moved. The script reports ACC, NMI, ARI, and macro-F1. By default, it uses the clustering head's assignments when a head is present and runs K-means on fused features otherwise. To evaluate on a CPU, use `--device cpu`.
