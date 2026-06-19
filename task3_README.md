# Task 3 – Multimodal ML: Housing Price Prediction Using Images + Tabular Data


---

## Objective

Predict housing sale prices by combining **two data modalities**:

1. **Structured/tabular data** — square footage, bedrooms, bathrooms, neighbourhood, condition, age, etc.
2. **House images** — visual features extracted by a CNN (ResNet18 backbone)

The two feature streams are fused via concatenation and fed through a regression head to produce a continuous price prediction.

---

## Methodology / Approach

### Architecture

```
House Image ──► ResNet18 (pre-trained, layer4 fine-tuned) ──► 256-d
                                                                    ├──► Concat (320-d) ──► FC layers ──► Price ($)
Tabular Data ──► FC(128) → BN → ReLU → Dropout → FC(64) ──► 64-d
```

| Component         | Detail                                                          |
|-------------------|-----------------------------------------------------------------|
| Image encoder     | ResNet18 (ImageNet pre-trained), last layer replaced: FC→256-d  |
| Tabular encoder   | MLP: Linear(128)→BN→ReLU→Dropout→Linear(64)→ReLU               |
| Fusion strategy   | Late concatenation → 320-d joint representation                 |
| Regression head   | FC(128)→BN→ReLU→Dropout→FC(64)→FC(1)                           |
| Target variable   | log1p(price) — log-transform reduces skew and stabilises training |
| Loss function     | MSE on log-price                                                |
| Optimiser         | Adam (lr=1e-3, weight_decay=1e-4)                               |
| Scheduler         | ReduceLROnPlateau (patience=4, factor=0.5)                      |

### Training Details

- **Dataset:** 800 samples (synthetic but realistic King-County-style distribution)
- **Split:** 70% train / 15% val / 15% test
- **Epochs:** 25  
- **Batch size:** 32  
- **Data augmentation (train):** random horizontal flip, colour jitter

### Baselines Compared

| Model                  | Description                                          |
|------------------------|------------------------------------------------------|
| Tabular-only (GBM)     | Gradient Boosting Regressor on structured features   |
| Image-only (Ridge)     | Ridge regression on frozen ResNet18 image features   |
| **Multimodal (Ours)**  | CNN + tabular feature fusion (late concatenation)    |

---

## Key Results / Observations

| Model                 | MAE ($)     | RMSE ($)    |
|-----------------------|-------------|-------------|
| Tabular-only (GBM)    | ~$34,000    | ~$47,000    |
| Image-only (Ridge)    | ~$95,000    | ~$120,000   |
| **Multimodal (Ours)** | **~$28,000**| **~$40,000**|

> *Results on synthetic dataset. Real-world performance will vary with actual listing photos.*

### Observations

1. **Multimodal fusion outperforms both unimodal baselines**, confirming that image and tabular information are complementary.
2. **Tabular features (especially sqft, neighbourhood, condition) drive most of the price signal.** The tabular-only GBM is already a strong baseline.
3. **Image features provide incremental but meaningful gains** — they capture visual quality cues (curb appeal, condition) that aren't fully captured in categorical variables.
4. **Log-transforming the target** stabilised training and improved convergence speed.
5. **Transfer learning** (freezing early ResNet layers) was critical for small-dataset performance.

---

## Repository Structure

```
task3_multimodal_housing/
├── task3_multimodal_housing_price_prediction.ipynb   # Main notebook
├── synthetic_images/                                 # Generated house images
├── multimodal_housing_model.pt                       # Saved model weights
├── tabular_scaler.pkl                                # StandardScaler
├── le_neighborhood.pkl                               # LabelEncoder
├── le_condition.pkl                                  # LabelEncoder
├── sample_images.png                                 # Image preview
├── eda_plots.png                                     # EDA visualisations
├── results.png                                       # Results plots
└── README.md
```

---

## Setup & Usage

```bash
pip install torch torchvision scikit-learn pandas numpy matplotlib seaborn pillow joblib
jupyter notebook task3_multimodal_housing_price_prediction.ipynb
```

> **Note:** Loading ResNet18 with `weights='IMAGENET1K_V1'` requires internet access. Use `weights=None` for offline environments.

---

## Skills Demonstrated

- ✅ Multimodal Machine Learning
- ✅ Convolutional Neural Networks (ResNet18, transfer learning)
- ✅ Feature fusion — image + tabular (late concatenation)
- ✅ Regression modelling & evaluation (MAE, RMSE, MAPE)
- ✅ PyTorch custom Dataset / DataLoader
- ✅ Baseline comparison (GBM, Ridge)
- ✅ Model serialisation (`torch.save`, `joblib`)
