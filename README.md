# PTACvC

PyTorch Repo for  **Prompt-Target-Driven Adaptive Cross-View Calibration for Deep Multi-View Clustering**.

## Overview

This study proposes a novel Prompt-Target-driven Adaptive Cross-view Calibration (PTACvC) framework for DMvC, consisting of Representation Learning (RL), Adaptive Cross-view Calibrator (ACvC), and Kernelized Divergence-regularized Clustering (KDC) modules.

- **Representation Learning (RL).** In RL, view-specific autoencoders learn low-level representations, while prompt networks extract high-level semantics. The view with the highest silhouette score is selected as the reliable view, whose prompt serves as a stable semantic anchor.
- **Adaptive Cross-View Calibration (ACvC).** In ACvC, the prompt of each remaining view is integrated with the reliable-view prompt to construct a comprehensive view-aware prompt target. A dynamic sample-wise gating mechanism then controls the residual calibration of the original representation toward this target, thereby injecting high-level semantic guidance into its low-level representation learning while avoiding excessive correction.
- **Kernelized Divergence-Regularized Clustering (KDC).** KDC employs differentiable divergence regularization to reduce cluster overlap and enhance partition separability.

![Overview of the PTACvC framework](./framework.png)

The overall framework of the proposed PTACvC for DMvC. The view-specific autoencoders and prompt networks in RL establish a two-level representation hierarchy.  The view with the highest silhouette score provides a detached semantic anchor. ACvC constructs a view-aware prompt target from each remaining-view prompt (\(v\neq A\)) and the reliable-view prompt and performs dynamic sample-wise gated residual calibration. Finally, KDC integrates the reference embedding with the refined representations and regularizes their soft partitions in a kernel space, yielding compact and well-separated clusters.

## Requirements

* Python 3.12.3
* PyTorch 2.11.0
* NumPy 1.26.4,
* SciPy 1.15.2
* scikit-learn 1.4.2.

# Usage

```bash
python train.py
```

*  Test by Released Result:

```bash
python test.py --checkpoint runs/wikipedia.pth
```

