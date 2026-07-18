# ============================================================
# Task 5: Decision Trees and Random Forests
# Elevate Labs - AI & ML Internship
# Dataset: Heart Disease Dataset
# Tools: Scikit-learn, Graphviz
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="darkgrid")
plt.rcParams['figure.figsize'] = (10, 6)

print("=" * 60)
print("  TASK 5: DECISION TREES & RANDOM FORESTS")
print("  Elevate Labs AI & ML Internship")
print("=" * 60)

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================
print("\n📌 STEP 1: Load Dataset")
print("-" * 40)

df = pd.read_csv('heart.csv')
print(f"✅ Dataset shape: {df.shape}")
print(f"✅ Columns: {df.columns.tolist()}")
print(f"✅ Target: 0 = no heart disease, 1 = heart disease")
print(f"\nClass distribution:\n{df['target'].value_counts()}")
print(f"\nMissing values: {df.isnull().sum().sum()}")

X = df.drop(columns=['target'])
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✅ Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ============================================================
# STEP 2: TRAIN DECISION TREE & VISUALIZE
# ============================================================
print("\n📌 STEP 2: Train Decision Tree Classifier")
print("-" * 40)

dt_full = DecisionTreeClassifier(random_state=42)
dt_full.fit(X_train, y_train)

y_pred_dt_full = dt_full.predict(X_test)
train_acc_full = accuracy_score(y_train, dt_full.predict(X_train))
test_acc_full = accuracy_score(y_test, y_pred_dt_full)

print(f"✅ Full Decision Tree (no depth limit):")
print(f"   Tree depth: {dt_full.get_depth()}")
print(f"   Train Accuracy: {train_acc_full:.4f}")
print(f"   Test Accuracy:  {test_acc_full:.4f}")
print(f"   Gap (train-test): {train_acc_full - test_acc_full:.4f}  <- large gap = overfitting")

# Visualize the tree (limited depth for readability)
plt.figure(figsize=(24, 12))
plot_tree(dt_full, max_depth=3, feature_names=X.columns, class_names=['No Disease', 'Disease'],
          filled=True, rounded=True, fontsize=9)
plt.title('Decision Tree Visualization (first 3 levels shown)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('decision_tree_full.png', dpi=150)
plt.close()
print("✅ Saved: decision_tree_full.png")

# ============================================================
# STEP 3: ANALYZE OVERFITTING - CONTROL TREE DEPTH
# ============================================================
print("\n📌 STEP 3: Overfitting Analysis - Depth Control")
print("-" * 40)

depths = range(1, 21)
train_scores = []
test_scores = []

for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt.fit(X_train, y_train)
    train_scores.append(accuracy_score(y_train, dt.predict(X_train)))
    test_scores.append(accuracy_score(y_test, dt.predict(X_test)))

plt.figure(figsize=(10, 6))
plt.plot(depths, train_scores, marker='o', label='Train Accuracy', color='steelblue')
plt.plot(depths, test_scores, marker='s', label='Test Accuracy', color='orange')
plt.xlabel('Max Tree Depth')
plt.ylabel('Accuracy')
plt.title('Decision Tree: Overfitting Analysis (Train vs Test Accuracy by Depth)', fontweight='bold')
plt.legend()
plt.xticks(depths)
plt.tight_layout()
plt.savefig('overfitting_analysis.png', dpi=150)
plt.close()
print("✅ Saved: overfitting_analysis.png")

best_depth = depths[np.argmax(test_scores)]
print(f"\n✅ Best depth (by test accuracy): {best_depth}")
print(f"   Test accuracy at best depth: {max(test_scores):.4f}")
print(f"\n💡 Deeper trees fit training data perfectly (near 100%) but test")
print(f"   accuracy plateaus/declines after a point — classic overfitting signature.")

# Train the optimal pruned tree
dt_pruned = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
dt_pruned.fit(X_train, y_train)
y_pred_pruned = dt_pruned.predict(X_test)
pruned_acc = accuracy_score(y_test, y_pred_pruned)
print(f"\n✅ Pruned Tree (max_depth={best_depth}) Test Accuracy: {pruned_acc:.4f}")

# ============================================================
# STEP 4: TRAIN RANDOM FOREST & COMPARE
# ============================================================
print("\n📌 STEP 4: Random Forest Classifier")
print("-" * 40)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
rf_train_acc = accuracy_score(y_train, rf.predict(X_train))
rf_test_acc = accuracy_score(y_test, y_pred_rf)

print(f"✅ Random Forest (100 trees):")
print(f"   Train Accuracy: {rf_train_acc:.4f}")
print(f"   Test Accuracy:  {rf_test_acc:.4f}")

print(f"\n📊 MODEL COMPARISON:")
comparison = pd.DataFrame({
    'Model': ['Decision Tree (full)', f'Decision Tree (depth={best_depth})', 'Random Forest'],
    'Train Accuracy': [train_acc_full, accuracy_score(y_train, dt_pruned.predict(X_train)), rf_train_acc],
    'Test Accuracy': [test_acc_full, pruned_acc, rf_test_acc]
})
print(comparison.to_string(index=False))
comparison.to_csv('model_comparison.csv', index=False)
print("\n✅ Saved: model_comparison.csv")

print(f"\nClassification Report (Random Forest):")
print(classification_report(y_test, y_pred_rf, target_names=['No Disease', 'Disease']))

# Confusion matrix comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
cm_dt = confusion_matrix(y_test, y_pred_pruned)
cm_rf = confusion_matrix(y_test, y_pred_rf)

sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
axes[0].set_title(f'Decision Tree (depth={best_depth}), Acc={pruned_acc:.3f}', fontweight='bold')
axes[0].set_ylabel('Actual'); axes[0].set_xlabel('Predicted')

sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=axes[1],
            xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
axes[1].set_title(f'Random Forest, Acc={rf_test_acc:.3f}', fontweight='bold')
axes[1].set_ylabel('Actual'); axes[1].set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('confusion_matrices_comparison.png', dpi=150)
plt.close()
print("✅ Saved: confusion_matrices_comparison.png")

# ============================================================
# STEP 5: FEATURE IMPORTANCE
# ============================================================
print("\n📌 STEP 5: Feature Importance")
print("-" * 40)

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'DecisionTree_Importance': dt_pruned.feature_importances_,
    'RandomForest_Importance': rf.feature_importances_
}).sort_values('RandomForest_Importance', ascending=False)

print(importance_df.to_string(index=False))
importance_df.to_csv('feature_importance.csv', index=False)
print("\n✅ Saved: feature_importance.csv")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
dt_imp_sorted = importance_df.sort_values('DecisionTree_Importance', ascending=True)
axes[0].barh(dt_imp_sorted['Feature'], dt_imp_sorted['DecisionTree_Importance'], color='steelblue')
axes[0].set_title('Decision Tree - Feature Importance', fontweight='bold')
axes[0].set_xlabel('Importance')

rf_imp_sorted = importance_df.sort_values('RandomForest_Importance', ascending=True)
axes[1].barh(rf_imp_sorted['Feature'], rf_imp_sorted['RandomForest_Importance'], color='green')
axes[1].set_title('Random Forest - Feature Importance', fontweight='bold')
axes[1].set_xlabel('Importance')

plt.tight_layout()
plt.savefig('feature_importance_comparison.png', dpi=150)
plt.close()
print("✅ Saved: feature_importance_comparison.png")

top_feature = importance_df.iloc[0]['Feature']
print(f"\n🔍 Most important feature (Random Forest): {top_feature}")

# ============================================================
# STEP 6: CROSS-VALIDATION
# ============================================================
print("\n📌 STEP 6: Cross-Validation Evaluation")
print("-" * 40)

cv_dt = cross_val_score(dt_pruned, X, y, cv=5, scoring='accuracy')
cv_rf = cross_val_score(rf, X, y, cv=5, scoring='accuracy')

print(f"Decision Tree 5-Fold CV scores: {cv_dt.round(4)}")
print(f"Decision Tree CV Mean: {cv_dt.mean():.4f} (+/- {cv_dt.std():.4f})")
print(f"\nRandom Forest 5-Fold CV scores: {cv_rf.round(4)}")
print(f"Random Forest CV Mean: {cv_rf.mean():.4f} (+/- {cv_rf.std():.4f})")

cv_results = pd.DataFrame({
    'Fold': list(range(1, 6)) * 2,
    'Model': ['Decision Tree']*5 + ['Random Forest']*5,
    'Accuracy': list(cv_dt) + list(cv_rf)
})
cv_results.to_csv('cross_validation_results.csv', index=False)
print("\n✅ Saved: cross_validation_results.csv")

plt.figure(figsize=(9, 6))
sns.boxplot(data=cv_results, x='Model', y='Accuracy', hue='Model', palette='Set2', legend=False)
sns.stripplot(data=cv_results, x='Model', y='Accuracy', color='black', alpha=0.6, size=8)
plt.title('5-Fold Cross-Validation: Decision Tree vs Random Forest', fontweight='bold')
plt.tight_layout()
plt.savefig('cross_validation_comparison.png', dpi=150)
plt.close()
print("✅ Saved: cross_validation_comparison.png")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("  ✅ TASK 5 (DECISION TREES & RANDOM FORESTS) COMPLETE!")
print(f"  📊 Decision Tree (pruned) Test Acc: {pruned_acc:.4f}")
print(f"  📊 Random Forest Test Acc:          {rf_test_acc:.4f}")
print(f"  📊 Random Forest CV Mean Acc:       {cv_rf.mean():.4f}")
print("  📁 Files saved:")
print("     - task5_decision_trees_random_forests.py")
print("     - decision_tree_full.png")
print("     - overfitting_analysis.png")
print("     - confusion_matrices_comparison.png")
print("     - feature_importance_comparison.png")
print("     - cross_validation_comparison.png")
print("     - model_comparison.csv")
print("     - feature_importance.csv")
print("     - cross_validation_results.csv")
print("     - README.md")
print("=" * 60)
