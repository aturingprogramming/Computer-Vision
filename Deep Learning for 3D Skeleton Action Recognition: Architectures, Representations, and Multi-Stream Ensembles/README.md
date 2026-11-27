# Deep Learning for 3D Skeleton Action Recognition: Architectures, Representations, and Multi-Stream Ensembles

A PyTorch exploration of deep learning architectures, temporal sampling strategies, and geometric motion representations for 3D skeleton-based human action recognition on the **NTU RGB+D 60** dataset (Cross-Subject protocol), engineered to run efficiently on memory-constrained GPUs.

## Overview

Recognizing human actions from 3D skeletal joint sequences requires capturing spatial anatomy, multi-scale temporal dynamics, and multi-person interactions while handling variable sequence durations and viewpoint shifts. This repository implements an end-to-end pipeline comparing classical neural baselines against multi-stream Spatial-Temporal Graph Convolutional Networks across multiple data representations and training paradigms.

## Architectures

* **Classical Baselines:** Multi-Layer Perceptron (MLP), 1D Temporal CNN, and 2D Spatio-Temporal CNN.
* **Attention-Enhanced ST-GCN (STCA-STGCN):** Spatial-Temporal Graph Convolutional Network incorporating:
  * Learnable edge importance weighting and adaptive graph adjacency matrices.
  * Multi-scale dilated temporal convolutions.
  * Lightweight Squeeze-and-Excitation channel and joint attention gates.
  * Multi-body masking and pooling for single- and two-person actions.

## Data Representations & Temporal Sampling

* **Four Complementary Geometric Streams:**
  1. **World Stream:** Root-centered 3D joint positions, anatomical bone vectors, and velocities.
  2. **Bone Stream:** Parent-to-child bone vectors and bone velocities.
  3. **Kinematic Stream:** Frame-to-frame joint velocities and accelerations.
  4. **Ego-Flow Stream:** Body-stabilized coordinates aligned to an orthonormal torso frame.
* **Temporal Modeling Strategies:**
  * Variable-length all-frames training using length-bucketed batch sampling.
  * Fixed-length uniform temporal binning for phase-aligned sequence representation.

## Training, Optimization & Diagnostics

* **Regularization & Augmentation:** Online 3D rotational augmentation, anatomical left-right joint mirroring, random temporal cropping, joint dropout, Mixup, and label smoothing.
* **Optimization & Memory Efficiency:** AdamW with linear warmup and cosine annealing, Exponential Moving Average (EMA) model weights, FP16 automatic mixed precision, gradient accumulation, and cached FP16 frame storage.
* **Inference & Visualization:** Multi-view Test-Time Augmentation (original, mirrored, and center-cropped views), log-probability multi-stream ensemble fusion, confusion matrix analysis, and interactive 3D skeleton sequence visualization.

## Requirements

* Python 3.9+
* PyTorch (with CUDA support)
* NumPy, Pandas, Scikit-Learn, Matplotlib
