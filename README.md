# Task 5: Decision Trees and Random Forests
### Elevate Labs — AI & ML Internship

---

## 🎯 Objective
Learn tree-based models for classification using the Heart Disease dataset — decision trees, overfitting control, random forests, and feature importance.

---

## 🛠️ Tools Used
- **Scikit-learn** — modeling, cross-validation
- **Graphviz** (via sklearn `plot_tree`) — tree visualization
- **Pandas / Matplotlib / Seaborn** — data handling & viz

---

## 📊 Dataset
**Heart Disease Dataset** — 303 samples, 13 features, binary target
- **Target:** 0 = No Disease (138), 1 = Disease (165)
- No missing values

---

## 📋 Steps Performed

### 1. Decision Tree Classifier + Visualization
Trained an unrestricted Decision Tree and visualized the top 3 levels.

| Metric | Value |
|--------|-------|
| Tree Depth | 8 |
| Train Accuracy | 1.0000 |
| Test Accuracy | 0.7049 |

**Train-test gap of 0.295 is a textbook overfitting signature** — the tree memorized the training data perfectly but generalizes poorly.

### 2. Overfitting Analysis — Depth Control
Tested `max_depth` from 1 to 20, tracking train vs test accuracy at each depth.

- **Best depth found:** 4
- **Pruned tree test accuracy:** 0.7869 (better than the unrestricted tree!)

As depth increases, train accuracy climbs toward 100% while test accuracy plateaus and eventually declines — classic bias-variance tradeoff visualization.

### 3. Random Forest vs Decision Tree

| Model | Train Accuracy | Test Accuracy |
|-------|----------------|----------------|
| Decision Tree (full, depth=8) | 1.0000 | 0.7049 |
| Decision Tree (pruned, depth=4) | 0.9050 | 0.7869 |
| **Random Forest (100 trees)** | 1.0000 | **0.8361** |

Random Forest outperforms both single trees on test accuracy despite also fitting training data perfectly — the ensemble's averaging across 100 trees reduces variance without needing manual depth tuning.

### 4. Feature Importance
Top predictors of heart disease (Random Forest):
1. `cp` (chest pain type) — 0.157
2. `thalach` (max heart rate achieved) — 0.117
3. `oldpeak` (ST depression induced by exercise) — 0.113
4. `thal` (thalassemia test result) — 0.107

Decision Tree importance is much more concentrated on fewer features (`cp` alone = 0.44) since a single tree greedily picks the best splits, while Random Forest spreads importance more evenly across many trees built on random feature subsets.

### 5. Cross-Validation (5-Fold)

| Model | CV Mean Accuracy | CV Std |
|-------|-------------------|--------|
| Decision Tree (pruned) | 0.7652 | ±0.0637 |
| **Random Forest** | **0.8382** | ±0.0288 |

Random Forest is both **more accurate** and **more stable** (lower standard deviation) across folds — a direct benefit of ensemble averaging (bagging).

---

## 📊 Visualizations Generated
| File | Description |
|------|-------------|
| `decision_tree_full.png` | Visualized decision tree (first 3 levels) |
| `overfitting_analysis.png` | Train vs test accuracy across tree depths |
| `confusion_matrices_comparison.png` | Decision Tree vs Random Forest confusion matrices |
| `feature_importance_comparison.png` | Feature importance side-by-side |
| `cross_validation_comparison.png` | 5-fold CV accuracy distribution boxplot |

---

## 💡 Key Learnings

**How a decision tree works:** Recursively splits data on the feature/threshold that best separates classes (measured by Gini impurity or entropy), building a tree of if-else decision rules until a stopping criterion (max depth, min samples) is reached.

**Entropy & Information Gain:** Entropy measures impurity/disorder in a node (0 = pure, 1 = maximally mixed for binary classes). Information Gain = entropy reduction from a split — the tree picks splits that maximize this gain.

**Why Random Forest beats a single tree:** It builds many decision trees on bootstrapped samples (bagging) with random feature subsets per split, then averages/votes their predictions — this reduces variance and overfitting that a single deep tree suffers from.

**Overfitting & Prevention:** Occurs when a model fits noise in training data rather than the underlying pattern (huge train-test gap). Prevented via: limiting max_depth, min_samples_split/leaf, pruning, or using ensembles like Random Forest.

**Bagging (Bootstrap Aggregating):** Training multiple models on random bootstrapped subsets of data (with replacement) and averaging their predictions — reduces variance without increasing bias. Random Forest = bagging + random feature selection at each split.

**Visualizing a decision tree:** `sklearn.tree.plot_tree()` (matplotlib-based) or exporting to Graphviz DOT format via `export_graphviz()` for more detailed rendering.

**Interpreting feature importance:** Scikit-learn computes it as the total reduction in impurity (Gini/entropy) contributed by each feature across all splits/trees, normalized to sum to 1 — higher values mean the feature was more useful for making accurate splits.

**Random Forest pros/cons:**
- ✅ Pros: Higher accuracy, less overfitting, handles non-linear relationships, provides feature importance, robust to outliers
- ❌ Cons: Less interpretable than a single tree, slower to train/predict, larger memory footprint, can still overfit on noisy data with too many/too-deep trees

---

## 🔗 Dataset Source
Heart Disease Dataset (UCI Cleveland-derived) — 303 samples, 13 clinical features
