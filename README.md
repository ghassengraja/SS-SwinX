# SS-SwinX: Self-Supervised Swin Cross  for Change Detection

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/Paper-Arxiv-red)](https://arxiv.org/abs/)

</div>

> **Abstract:** Cross View Change detection (CD) using dual-temporal remote sensing images (e.g., Satellite and UAV imagery) relies heavily on effectively capturing cross-modal interactions. In this repository, we provide the official PyTorch implementation of **SS-SwinX**, a novel Self-Supervised Swin Transformer with channel attention framework that leverages Cross Attention. The method introduces a two-phase learning pipeline: (Phase 1) Contrastive Pre-training to learn powerful alignment features via InfoNCE loss, and (Phase 2) predictive training to precisely detect chnage.

---

##  Architecture

<p align="center">
  <img src="assets/ss_swinx_architecture.png" alt="SS-SwinX Architecture Diagram" width="800">
</p>

*Figure 1: Overview of the SS-SwinX pipeline demonstrating Phase 1 Pre-training leveraging contrastive InfoNCE loss across Satellite and UAV inputs, followed by Phase 2 fully-supervised segmentation with EMA temporal consistency.*

---

##  Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ghassengraja/SS-SwinX.git
   cd SS-SwinX
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   conda create -n ssswinx python=3.9 -y
   conda activate ssswinx
   pip install -r requirements.txt
   ```

---

##  Dataset Preparation

The focus of our experiments relies on the **SUES-200** dataset (a cross view dataset). Ensure your datasets adhere to the following structure before initiating training.

```text
datasets/
├── SUES-200/
│   ├── Satellite/
│   │   ├── train/
│   │   └── val/
│   └── UAV/
│       ├── train/
│       └── val/
```
Update `Config.sat_root` and `Config.uav_root` inside `utils/utils.py` to point to your dataset directories.

---

##  Training

Training Pipeline involves a two-phase optimization procedure leveraging LAMB for Phase 1 and AdamW with EMA for Phase 2.

### Phase 1: Contrastive Pre-training
During Phase 1, the SwinTransformerV2Cross encoder is trained via Contrastive InfoNCE loss (incorporating Region Index definitions) between Satellite and UAV feature representations.

```bash
python train_phase1.py --batch_size 50 --epochs 20 --lr 1e-4
```
*Weights will be saved to the `checkpoints` directory, specifically configured in `Config.p1_save_path`.*

### Phase 2: Downstream Fine-tuning (Change Detection)
Initialize the SS_SwinX encoder with the Phase 1 pre-trained weights to optimize towards change detection downstream tasks. The pipeline integrates a consistency training mechanism.

```bash
python train_phase2.py --batch_size 8 --epochs 50 --lr 1e-4
```
*Predictions map the change probability. Trained models are exported as `encoder_decoder.pth`.*

---

##  Evaluation Metrics

During validation, the repository tracks core metrics for semantic segmentation and change detection:
- **F1-Score**
- **Intersection over Union (IoU)**
- **Precision & Recall**

These are directly logged during `train_phase2.py` evaluations alongside the epoch losses.

---

##  Citation

If you find this repository or our paper useful for your research, please cite our work:

```bibtex
@article{author2026ssswinx,
  title={Cross-View Change Detection via Self-Supervised Learning},
  author={Ghassen Graja, Olfa Besbes, Takoua Abdellatif},
  journal={Journal of Selected Topics in Applied Earth Observations and Remote Sensing / ArXiv},
  year={2026}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
