# Higgs Boson Classification with Machine Learning

This project presents a solution to the Kaggle Higgs Boson Machine Learning Challenge:
https://www.kaggle.com/competitions/higgs-boson/overview

The goal is to classify events from the ATLAS experiment at the Large Hadron Collider as either **signal (Higgs boson)** or **background**, using supervised machine learning.

---

## Dataset

The dataset consists of:
- 30 input features (kinematic and event-level variables)
- 1 target label (signal `s` or background `b`)
- 1 event weight (reflecting physical cross-sections)

Invalid values (encoded as -999) are treated as missing data and replaced using the mean of each feature computed from the training set. The same statistics are applied to the test set.

---

## Preprocessing

- Features are standardized using the mean and standard deviation of the training data.
- Event weights are normalized separately for signal and background classes.
- The dataset is split into:
  - 80% training
  - 20% validation

---

## Model

A fully connected neural network is implemented in PyTorch with architecture:

30 → 64 → 32 → 2

- ReLU activation functions introduce non-linearity
- Dropout (p = 0.2) is used for regularization

---

## Training

- Loss function: weighted CrossEntropyLoss
- Optimizer: Adam (learning rate = 1e-3)
- Batch size: 64

Event weights are incorporated directly into the loss function to reflect the underlying physics distribution.

---

## Evaluation Metrics

Multiple metrics are used:

- **Accuracy**: standard classification metric (using threshold = 0.5)
- **ROC-AUC**: measures separability between signal and background
- **AMS (Approximate Median Significance)**: the competition metric

The AMS score is computed on the validation set.

---

## Threshold Optimization

Instead of using a fixed classification threshold (e.g. 0.5), the decision threshold is optimized to maximize the AMS score.

For each epoch:
- predicted probabilities are computed on the validation set
- a scan over thresholds is performed
- the threshold that maximizes AMS is selected

The model and threshold corresponding to the best AMS are saved and used for final predictions.

---

## Results

- ROC curve is computed and plotted
- Feature importances are estimated from the first layer weights
- A sorted importance plot is produced

The final model achieves an AMS score of approximately **3.0** on Kaggle.

### ROC Curve
![ROC Curve](plots/ROC_curve.png)

### Feature Importance
![Feature Importance](plots/feature_importance.png)

---

## Feature Importance

Feature importance is approximated using the average absolute value of the weights in the first layer. This provides a simple interpretation of which variables contribute most to the classification.

---

## Output

The final predictions are written to `output.csv` in the required Kaggle format:

- EventId
- RankOrder (based on signal probability)
- Class (signal `s` or background `b`)

---

## Remarks

This project combines domain knowledge from particle physics with modern machine learning techniques, including:
- handling of weighted events
- threshold optimization for physics-driven metrics
- interpretability through feature importance
