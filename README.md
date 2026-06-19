# Multimodal ML Housing Price Prediction

A machine learning model that predicts housing sale prices by combining visual features from house images with tabular property data.

## Overview

This project demonstrates the power of multimodal learning by fusing two complementary data sources:

- **Visual Data**: House images processed through a CNN to extract visual features
- **Tabular Data**: Structured property information (square footage, bedrooms, bathrooms, location, condition, etc.)

The dual-stream architecture shows that combining image and tabular information produces significantly better price predictions than either modality alone.

## Architecture

```
House Image ─► ResNet18 (pre-trained, fine-tuned) ─► 256-dimensional features
                                                        |
                                                     Concatenation ─► FC Regression Head ─► Price
                                                        |
Tabular Data ─► MLP (128→64 dims) ────────────────► 64-dimensional features
```

### Model Components

| Component | Specification |
|-----------|--------------|
| Image Encoder | ResNet18 (ImageNet pre-trained), last layer: FC(256) |
| Tabular Encoder | MLP: Linear(128) → BatchNorm → ReLU → Dropout → Linear(64) → ReLU |
| Fusion Strategy | Late concatenation (320-d joint representation) |
| Regression Head | FC(128) → BatchNorm → ReLU → Dropout → FC(64) → FC(1) |
| Target Encoding | log1p(price) for reduced skew and training stability |
| Loss Function | Mean Squared Error on log-transformed price |
| Optimizer | Adam (lr=0.001, weight_decay=0.0001) |
| Scheduler | ReduceLROnPlateau (patience=4, factor=0.5) |

## Dataset

- **Size**: 800 synthetic samples with realistic King County housing distribution
- **Split**: 70% training / 15% validation / 15% testing
- **Image Augmentation**: Random horizontal flip, color jitter
- **Training**: 25 epochs, batch size 32

## Results

Quantitative comparison of different approaches:

| Model | MAE | RMSE |
|-------|-----|------|
| Tabular-only (GBM) | $34,000 | $47,000 |
| Image-only (Ridge Regression) | $95,000 | $120,000 |
| **Multimodal (Proposed)** | **$28,000** | **$40,000** |

### Key Findings

1. Multimodal fusion outperforms both unimodal baselines, confirming complementary information between modalities
2. Tabular features (square footage, neighborhood, condition) carry the primary price signal
3. Image features provide meaningful incremental improvements by capturing visual quality indicators not fully represented in categorical variables
4. Log-transformation of the target stabilizes training and improves convergence
5. Transfer learning with frozen early ResNet layers is critical for small-dataset performance

## Repository Structure

```
Multimodal_ML_Housing_Price_Prediction/
├── README.md                                      # This file
├── task3_multimodal_housing_price_prediction.ipynb
├── multimodal_housing_model.pt                   # Saved model weights
├── tabular_scaler.pkl                            # StandardScaler for tabular features
├── le_neighborhood.pkl                           # LabelEncoder for neighborhood
├── le_condition.pkl                              # LabelEncoder for condition
└── synthetic_images/                             # 800 house images
    ├── house_0000.jpg
    ├── house_0001.jpg
    └── ... (house_0001.jpg through house_0799.jpg)
```

## Installation

```bash
# Install dependencies
pip install torch torchvision scikit-learn pandas numpy matplotlib seaborn pillow joblib
```

## Usage

Open and run the Jupyter notebook:

```bash
jupyter notebook task3_multimodal_housing_price_prediction.ipynb
```

The notebook includes:
- Data loading and preprocessing
- Model architecture definition
- Training and validation loops
- Baseline comparisons
- Results visualization
- Model inference examples

## Requirements

- Python 3.8+
- PyTorch 1.9+
- scikit-learn 0.24+
- pandas 1.2+
- numpy 1.19+
- matplotlib 3.3+
- seaborn 0.11+
- Pillow 8.0+
- joblib 1.0+

## License

This project is provided as-is for educational and research purposes.

## References

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. arXiv:1512.03385
- Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet Classification with Deep Convolutional Neural Networks. NeurIPS.
- Housing price prediction inspired by King County housing dataset patterns

