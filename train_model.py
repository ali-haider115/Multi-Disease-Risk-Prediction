
import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Create folders
os.makedirs('models', exist_ok=True)
os.makedirs('output', exist_ok=True)

# Load dataset
df = pd.read_csv(
    'dataset/Data Warehouse Multiclass.csv',
    low_memory=False
)

# Remove duplicates and missing target values
df = df.drop_duplicates()
df = df.dropna(subset=['sublabel'])

# Separate target
y = df['sublabel'].astype(str)

# Remove unnecessary columns
X = df.drop(columns=[
    'sublabel',
    'label',
    'disease_flags',
    'diabetes',
    'hypertension',
    'heart_disease',
    'composite_key',
    'source_dataset'
])

# Remove columns containing only missing values
X = X.dropna(axis=1, how='all')

# Store missing value replacements
fill_values = {}

# Handle missing values
for col in X.columns:

    if X[col].dtype == 'object' or X[col].dtype == 'string':

        if not X[col].mode().empty:
            fill_values[col] = X[col].mode()[0]
            X[col] = X[col].fillna(fill_values[col])

    else:
        fill_values[col] = X[col].median()
        X[col] = X[col].fillna(fill_values[col])

# Store original input columns
input_columns = X.columns.tolist()

# Store categorical options
categorical_options = {
    col: X[col].unique().tolist()
    for col in X.select_dtypes(
        include=['object', 'string', 'category']
    ).columns
}

# Encode target labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Convert categorical features into numerical values
X = pd.get_dummies(X)

# Store feature columns
feature_columns = X.columns.tolist()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Scale features for KNN and Logistic Regression
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define models
models = {
    'KNN': KNeighborsClassifier(n_neighbors=5),

    'Decision Tree': DecisionTreeClassifier(
        random_state=42,
        class_weight='balanced'
    ),

    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    ),

    'Logistic Regression': LogisticRegression(
        max_iter=1000,
        class_weight='balanced'
    )
}

# Train and evaluate models
results = {}
trained_models = {}

print("\n========== MODEL COMPARISON ==========\n")

for name, model in models.items():

    if name in ['KNN', 'Logistic Regression']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred) * 100

    results[name] = accuracy
    trained_models[name] = model

    print(f"{name} Accuracy: {accuracy:.2f}%")

# Display accuracy results
print("\n========== ACCURACY RESULTS ==========\n")

for name, accuracy in results.items():
    print(f"{name}: {accuracy:.2f}%")

# Select best model
best_name = max(results, key=results.get)
best_model = trained_models[best_name]

print("\n========== BEST MODEL ==========")
print("Best Model:", best_name)
print(f"Best Accuracy: {results[best_name]:.2f}%")

# Make predictions using best model
if best_name in ['KNN', 'Logistic Regression']:
    y_pred = best_model.predict(X_test_scaled)
else:
    y_pred = best_model.predict(X_test)

# Classification report
report = classification_report(
    y_test,
    y_pred,
    target_names=encoder.classes_,
    zero_division=0
)

print("\n========== CLASSIFICATION REPORT ==========\n")
print(report)

# Save classification report
with open('output/classification_report.txt', 'w') as file:
    file.write(f"Best Model: {best_name}\n")
    file.write(f"Accuracy: {results[best_name]:.2f}%\n\n")
    file.write(report)

# Save accuracy results
accuracy_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': list(results.values())
})

accuracy_df.to_csv(
    'output/model_accuracy.csv',
    index=False
)

# Accuracy comparison graph
plt.figure(figsize=(9, 5))

plt.bar(results.keys(), results.values())

plt.title('Machine Learning Model Accuracy Comparison')
plt.xlabel('Models')
plt.ylabel('Accuracy (%)')
plt.ylim(0, 100)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig('output/model_accuracy.png')
plt.close()

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(10, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=encoder.classes_
)

display.plot(
    ax=ax,
    cmap='Blues',
    xticks_rotation=90,
    colorbar=False
)

plt.title(f'Confusion Matrix - {best_name}')
plt.tight_layout()

plt.savefig('output/confusion_matrix.png')
plt.close()

# Save best model
with open('models/best_model.pkl', 'wb') as file:
    pickle.dump(best_model, file)

# Save label encoder
with open('models/label_encoder.pkl', 'wb') as file:
    pickle.dump(encoder, file)

# Save scaler
with open('models/scaler.pkl', 'wb') as file:
    pickle.dump(scaler, file)

# Save feature columns
with open('models/feature_columns.pkl', 'wb') as file:
    pickle.dump(feature_columns, file)

# Save best model name
with open('models/best_model_name.pkl', 'wb') as file:
    pickle.dump(best_name, file)

# Save input metadata
with open('models/input_metadata.pkl', 'wb') as file:
    pickle.dump({
        'input_columns': input_columns,
        'categorical_options': categorical_options,
        'fill_values': fill_values,
        'feature_columns': feature_columns
    }, file)

# Final message
print("\n========== SAVING COMPLETED ==========")
print("Best Model:", best_name)
print("Model files saved in models/ folder")
print("Reports and graphs saved in output/ folder")
print("\nTraining completed successfully!")
