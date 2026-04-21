import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_validate
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import mutual_info_classif
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os

#  Data Loading
tracks = pd.read_csv("fma-rock-vs-hiphop.csv")
echonest_metrics = pd.read_json("echonest-metrics.json", precise_float=True)
echo_tracks = pd.merge(
    echonest_metrics,
    tracks[['track_id', 'genre_top']],
    how='inner',
    on='track_id'
)
print("Dataset shape:", echo_tracks.shape)

#  Preprocessing
features = echo_tracks.drop(['track_id', 'genre_top'], axis=1)
labels = echo_tracks['genre_top']
print("Feature shape:", features.shape)

# +
features = echo_tracks.drop(['track_id', 'genre_top'], axis=1)
labels = echo_tracks['genre_top']
track_ids = echo_tracks['track_id']

X_rest, X_demo, y_rest, y_demo, id_rest, id_demo = train_test_split(
    features,
    labels,
    track_ids,
    test_size=5,
    random_state=42,
    stratify=labels
)

X_train, X_test, y_train, y_test = train_test_split(
    X_rest,
    y_rest,
    test_size=10,
    random_state=42,
    stratify=y_rest
)
# -

#  Baseline Models
baseline_lr_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=0.95)),
    ('clf', LogisticRegression(max_iter=1000, random_state=42))
])

baseline_dt_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=0.95)),
    ('clf', DecisionTreeClassifier(random_state=42))
])

#  Improved Models
improved_rf_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('select', SelectKBest(score_func=mutual_info_classif, k=5)),
    ('clf', RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42))
])

improved_gb_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('select', SelectKBest(score_func=mutual_info_classif, k=5)),
    ('clf', GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=42))
])

#  Evaluation helper

def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    print(f"\n===== {name} =====")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))
    return {'name': name, 'accuracy': accuracy, 'f1': f1, 'model': model}

#  Baseline evaluation
results = []
result = evaluate_model(
    "Baseline PCA + Logistic Regression",
    baseline_lr_pipeline,
    X_train,
    X_test,
    y_train,
    y_test
)
results.append(result)
baseline_lr_pipeline = result['model']

result = evaluate_model(
    "Baseline PCA + Decision Tree",
    baseline_dt_pipeline,
    X_train,
    X_test,
    y_train,
    y_test
)
results.append(result)
baseline_dt_pipeline = result['model']

#  Improved evaluation
result = evaluate_model(
    "Improved SelectKBest + Random Forest",
    improved_rf_pipeline,
    X_train,
    X_test,
    y_train,
    y_test
)
results.append(result)
improved_rf_pipeline = result['model']

result = evaluate_model(
    "Improved SelectKBest + Gradient Boosting",
    improved_gb_pipeline,
    X_train,
    X_test,
    y_train,
    y_test
)
results.append(result)
improved_gb_pipeline = result['model']

#  Cross Validation
print("\n===== 10-fold Cross Validation =====")
kf = KFold(n_splits=10, shuffle=True, random_state=42)
scoring = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
cv_accuracies = []

cv_results = cross_validate(
    baseline_lr_pipeline,
    X_train,
    y_train,
    cv=kf,
    scoring=scoring,
    n_jobs=-1
)
cv_accuracies.append(cv_results['test_accuracy'].mean())
print("Baseline PCA + Logistic Regression CV Mean Accuracy:", cv_results['test_accuracy'].mean())
print("Baseline PCA + Logistic Regression CV Mean Precision:", cv_results['test_precision_weighted'].mean())
print("Baseline PCA + Logistic Regression CV Mean Recall:", cv_results['test_recall_weighted'].mean())
print("Baseline PCA + Logistic Regression CV Mean F1-score:", cv_results['test_f1_weighted'].mean())

cv_results = cross_validate(
    baseline_dt_pipeline,
    X_train,
    y_train,
    cv=kf,
    scoring=scoring,
    n_jobs=-1
)
cv_accuracies.append(cv_results['test_accuracy'].mean())
print("Baseline PCA + Decision Tree CV Mean Accuracy:", cv_results['test_accuracy'].mean())
print("Baseline PCA + Decision Tree CV Mean Precision:", cv_results['test_precision_weighted'].mean())
print("Baseline PCA + Decision Tree CV Mean Recall:", cv_results['test_recall_weighted'].mean())
print("Baseline PCA + Decision Tree CV Mean F1-score:", cv_results['test_f1_weighted'].mean())

cv_results = cross_validate(
    improved_rf_pipeline,
    X_train,
    y_train,
    cv=kf,
    scoring=scoring,
    n_jobs=-1
)
cv_accuracies.append(cv_results['test_accuracy'].mean())
print("Improved SelectKBest + Random Forest CV Mean Accuracy:", cv_results['test_accuracy'].mean())
print("Improved SelectKBest + Random Forest CV Mean Precision:", cv_results['test_precision_weighted'].mean())
print("Improved SelectKBest + Random Forest CV Mean Recall:", cv_results['test_recall_weighted'].mean())
print("Improved SelectKBest + Random Forest CV Mean F1-score:", cv_results['test_f1_weighted'].mean())

cv_results = cross_validate(
    improved_gb_pipeline,
    X_train,
    y_train,
    cv=kf,
    scoring=scoring,
    n_jobs=-1
)
cv_accuracies.append(cv_results['test_accuracy'].mean())
print("Improved SelectKBest + Gradient Boosting CV Mean Accuracy:", cv_results['test_accuracy'].mean())
print("Improved SelectKBest + Gradient Boosting CV Mean Precision:", cv_results['test_precision_weighted'].mean())
print("Improved SelectKBest + Gradient Boosting CV Mean Recall:", cv_results['test_recall_weighted'].mean())
print("Improved SelectKBest + Gradient Boosting CV Mean F1-score:", cv_results['test_f1_weighted'].mean())

# Evaluation Metrics Collection
model_names = [r['name'] for r in results]
accuracies = [r['accuracy'] for r in results]
f1_scores = [r['f1'] for r in results]

# Plot Generation
os.makedirs('./figures', exist_ok=True)

def plot_bar_chart(values, labels, title, filename, ylabel):
    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, values)
    plt.title(title, fontsize=14)
    plt.ylabel(ylabel, fontsize=12)
    plt.xticks(rotation=45, ha='right')
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    plt.tight_layout()
    plt.savefig(f'./figures/{filename}', dpi=300, bbox_inches='tight')
    plt.close()

# 1. Model Accuracy Comparison
plot_bar_chart(accuracies, model_names, 'Model Accuracy Comparison', 'accuracy_comparison.png', 'Accuracy')

# 2. Model F1-score Comparison
plot_bar_chart(f1_scores, model_names, 'Model F1-Score Comparison', 'f1_comparison.png', 'F1-Score')

# 3. 10-fold CV Accuracy Comparison
plot_bar_chart(cv_accuracies, model_names, '10-Fold Cross Validation Accuracy Comparison', 'cv_accuracy_comparison.png', 'CV Accuracy')

# 4. Confusion Matrices for All Models
from sklearn.metrics import confusion_matrix
class_labels = ['Hip-Hop', 'Rock']

for result in results:
    y_pred = result['model'].predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_labels,
                yticklabels=class_labels)
    plt.title(f'Confusion Matrix - {result["name"]}', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    filename = f'./figures/confusion_matrix_{result["name"].replace(" ", "_").replace("+", "plus").replace("/", "-")}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

# 4b. Confusion Matrix Comparison Plot
n_models = len(results)
cols = 2
rows = (n_models + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(cols * 7, rows * 6))
axes = axes.flatten()
for ax, result in zip(axes, results):
    y_pred = result['model'].predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_labels,
                yticklabels=class_labels,
                ax=ax, cbar=False)
    ax.set_title(result['name'], fontsize=12)
    ax.set_xlabel('Predicted', fontsize=10)
    ax.set_ylabel('True', fontsize=10)

for ax in axes[n_models:]:
    ax.axis('off')

plt.tight_layout()
plt.savefig('./figures/confusion_matrix_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# 5. Feature Importance for Random Forest
rf_model = results[2]['model']  # SelectKBest + Random Forest
feature_importances = rf_model.named_steps['clf'].feature_importances_
selected_features = rf_model.named_steps['select'].get_support(indices=True)
feature_names = features.columns[selected_features]
indices = feature_importances.argsort()[::-1]
plt.figure(figsize=(10, 6))
plt.barh(range(len(indices)), feature_importances[indices])
plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
plt.xlabel('Feature Importance', fontsize=12)
plt.title('Random Forest Feature Importance', fontsize=14)
plt.tight_layout()
plt.savefig('./figures/rf_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()

# Save Figures
# Summary DataFrame
summary_df = pd.DataFrame({
    'Model': model_names,
    'Accuracy': accuracies,
    'F1-Score': f1_scores,
    'CV Accuracy': cv_accuracies
})
summary_df.to_csv('./figures/model_results.csv', index=False)



# DEMO（UNSEEN data）

# +
print("\n===== Demo Prediction (Unseen Data) =====")

best_model = improved_rf_pipeline 

demo_pred = best_model.predict(X_demo)

for i in range(len(X_demo)):
    print(f"Example {i+1}")
    print(f"Track ID: {id_demo.iloc[i]}")
    print(f"True: {y_demo.iloc[i]}")
    print(f"Pred: {demo_pred[i]}")
    print("-" * 30)

print("Demo accuracy:", (demo_pred == y_demo).mean())

# +
probs = best_model.predict_proba(X_demo)

for i in range(len(X_demo)):
    print(f"Example {i+1}")
    print(f"True: {y_demo.iloc[i]}")
    print(f"Pred: {demo_pred[i]}")
    print(f"Confidence: {probs[i].max():.3f}")
    print("-" * 30)
# -


