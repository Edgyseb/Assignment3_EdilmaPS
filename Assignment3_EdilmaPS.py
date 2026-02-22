#%%
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from ast import Lambda
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.feature_selection import VarianceThreshold, SelectKBest, chi2, RFE
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt
#&&

Trail1 = pd.read_csv('Trail1_extracted_features_acceleration_m1ai1.csv')
Trail2 = pd.read_csv('Trail2_extracted_features_acceleration_m1ai1_1.csv')
Trail3 = pd.read_csv('Trail3_extracted_features_acceleration_m2ai0.csv')
#&&
df = pd.concat([Trail1, Trail2, Trail3], ignore_index=True)
print(f"Combined dataset shape: {df.shape}")
print(f"Event distribution:\n{df['event'].value_counts()}")
#%%
cols_to_drop = ['start_time', 'axle', 'cluster', 'tsne_1', 'tsne_2']
df.drop(columns=cols_to_drop, errors='ignore', inplace=True)
print(f"Dataset shape after dropping columns: {df.shape}")
print(f"Remaining columns: {df.columns.tolist()}")
#%%
if 'event' in df.columns:
    df['event'] = df['event'].apply(lambda x: 0 if str(x).strip().lower() == 'normal' else 1)
    print("Class distribution efter encoding:")
    print(f"Normal (0) {(df['event'] == 0).sum()}")
    print(f"Event (1) {(df['event'] == 1).sum()}")
#%%
df.isna().sum() 
features = df.drop(columns=['event'])
target = df['event']
print(f"Features shape: {features.shape}, Target shape: {target.shape}")
#%%
features_train, features_test, target_train, target_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )
print(f"Training set shape: {features_train.shape[0]}, samples")
print(f"Testing set shape: {features_test.shape[0]}, samples")
#%%
scaler = StandardScaler()
features_train_scaled = pd.DataFrame(scaler.fit_transform(features_train), columns=features_train.columns)
print(f"Before scaling - Mean: {features_train.mean().mean():.4f}, Std: {features_train.std().mean():.4f}")
print(f"After scaling - Mean: {features_train_scaled.mean().mean():.4f}, Std: {features_train_scaled.std().mean():.4f}")
#%%
svm_model = SVC(kernel='rbf', random_state=42)
svm_model.fit(features_train, target_train)
#%%
target_pred = svm_model.predict(features_test)
accuracy = accuracy_score(target_test, target_pred)
print(f"SVM Accuracy (80/20 split): {accuracy:.4f}")
print("Classification report:")
print(classification_report(target_test, target_pred, target_names=['Normal (0)', 'Event (1)']))
#%%
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
svm_model = SVC(kernel='rbf', random_state=42)
cv_scores = cross_val_score(svm_model, features_train_scaled, target_train, cv=skf, scoring='accuracy')
print(f"K-fold Cross-validation Results (5-Fold):")
for i, score in enumerate(cv_scores, 1):
    print(f"Fold {i}: Accuracy = {score:.4f}")
    print(f"nMean Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")   
#%%
selector = VarianceThreshold(threshold=0.01)
features_train_var = selector.fit_transform(features_train_scaled)
vt_features = features_train.columns[selector.get_support()].tolist()
print(f"Variance Thresholding: {len(vt_features)} features selected")
print(f"Selected features: {vt_features}")
#%%
features_train_positive = MinMaxScaler().fit_transform(features_train_scaled)
selector_chi2 = SelectKBest(chi2, k=10)
features_train_chi2 = selector_chi2.fit_transform(features_train_positive, target_train)
chi2_features = features_train.columns[selector_chi2.get_support()].tolist()
print(f"SelectKBest: {len(chi2_features)} features selected")
print(f"Features: {chi2_features}")
#%%
estimator = LogisticRegression(max_iter=1000, random_state=42)
selector_rfe = RFE(estimator, n_features_to_select=10, step=1)
selector_rfe.fit(features_train_scaled, target_train)
rfe_features = features_train.columns[selector_rfe.get_support()].tolist()
print(f"RFE: {len(rfe_features)} features selected")
print(f"Features: {rfe_features}")
#%%
tree_model = ExtraTreesClassifier(n_estimators=100, random_state=42)
tree_model.fit(features_train_scaled, target_train)
importances = tree_model.feature_importances_
threshold = importances.mean()
tree_features = features_train.columns[importances > threshold].tolist()
print(f"Tree-based Feature Importance: {len(tree_features)} features selected")
print(f"Features: {tree_features}")
#&&
for feat, imp in zip(features.columns, importances):
    print(f"{feat}: {imp:.4f}")
#%%
results = {}
feature_sets_raw = {
    'All Feature': features_train_scaled,
    'Variance Threshold': features_train_scaled[vt_features],
    'Chi-Squared': features_train_scaled[chi2_features],
    'RFE': features_train_scaled[rfe_features],
    'Tree-based': features_train_scaled[tree_features],
}
for name, features_train_subset in feature_sets_raw.items():
    svm = SVC(kernel='rbf', random_state=42)
    scores = cross_val_score(svm_model, features_train_subset, target_train, cv=skf, scoring='accuracy')
    results[name] = (scores.mean(), scores.std(), features_train_subset.shape[1])
    print(f"Summary - {name}: mean={scores.mean():.4f}, std={scores.std():.4f}, features={features_train_subset.shape[1]}")
#%%
feat_imp_df = pd.DataFrame({
        "feature": list(features_train),
        "importance": list(importances)
    })
feat_imp_df = feat_imp_df.sort_values("importance", ascending=False).reset_index(drop=True)

plt.figure(figsize=(10, max(4, 0.3 * len(feat_imp_df))))
colors = sns.color_palette("viridis", n_colors=len(feat_imp_df))
plt.barh(feat_imp_df["feature"], feat_imp_df["importance"], color=colors)
plt.gca().invert_yaxis()  
plt.title("All features")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()
#&&