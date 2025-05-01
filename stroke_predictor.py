import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from joblib import dump, load
import tkinter as tk
from tkinter import ttk, messagebox
import shap





# --- 1. More Sophisticated EDA ---
print("\n--- 1. More Sophisticated EDA ---")

# Load the dataset
data = pd.read_csv('stroke_data.csv')









# --- 2. Advanced Data Preprocessing ---
print("\n--- 2. Advanced Data Preprocessing ---")

# Separate features (X) and target (y)
X = data.drop('stroke', axis=1)
y = data['stroke']

# Identify numerical and categorical columns
numerical_cols = X.select_dtypes(include=np.number).columns
categorical_cols = X.select_dtypes(include='object').columns

# Create preprocessing pipelines for numerical features
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),  # Handle missing numerical data
    ('scaler', StandardScaler())                 # Scale numerical features
])

# Create a preprocessor using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', 'passthrough', categorical_cols)  # We'll handle one-hot encoding separately
    ],
    remainder='passthrough'
)

# Apply the preprocessing
X_processed = preprocessor.fit_transform(X)

# Get the number of numerical columns
num_numerical_cols = len(numerical_cols)

# Create the processed numerical DataFrame
X_processed_numerical = pd.DataFrame(X_processed[:, :num_numerical_cols], columns=numerical_cols)

# Apply one-hot encoding to categorical features
X_processed_categorical = pd.get_dummies(X[categorical_cols], drop_first=True)

# Concatenate the processed numerical and categorical features
X_processed = pd.concat([X_processed_numerical, X_processed_categorical], axis=1)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42, stratify=y)

print("Processed Training Data:")
print(X_train.head())
print("\nProcessed Testing Data:")
print(X_test.head())
print("\n")






# --- 3. Cross-Validation ---
print("\n--- 3. Cross-Validation ---")

# Define the model
model = LogisticRegression(random_state=42, solver='liblinear', class_weight='balanced')

# Perform Stratified K-Fold cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores_accuracy = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
cv_scores_roc_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')

print(f"Cross-validation Accuracy Scores: {cv_scores_accuracy}")
print(f"Mean CV Accuracy: {cv_scores_accuracy.mean():.4f}")
print(f"Cross-validation ROC AUC Scores: {cv_scores_roc_auc}")
print(f"Mean CV ROC AUC: {cv_scores_roc_auc.mean():.4f}")
print("\n")

# Train the model on the entire training set
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Evaluate the model on the test set
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print("--- Model Evaluation on Test Set ---")
print(f"Test Accuracy: {accuracy:.4f}")
print("\nClassification Report:\n{report}")
print("\nConfusion Matrix:\n{cm}")
print(f"\nTest ROC AUC: {roc_auc:.4f}")
print("\n")







# --- 4. Model Interpretability (Basic with Logistic Regression) ---
print("\n--- 4. Model Interpretability (Basic with Logistic Regression) ---")

# Get feature names (after preprocessing)
feature_names = X_train.columns

# Get coefficients of the Logistic Regression model
coefficients = model.coef_[0]

# Create a DataFrame of feature names and their coefficients
feature_importance = pd.DataFrame({'Feature': feature_names, 'Coefficient': coefficients})
feature_importance['Abs_Coefficient'] = np.abs(feature_importance['Coefficient'])
feature_importance = feature_importance.sort_values(by='Abs_Coefficient', ascending=False)

print("Feature Importance (Logistic Regression Coefficients):")
print(feature_importance)
print("\nNote: Positive coefficients increase the log-odds of stroke, negative coefficients decrease it.")








# --- 5. Saving and Loading the Model ---
print("\n--- 5. Saving and Loading the Model ---")

model_filename = 'stroke_prediction_model.joblib'
dump(model, model_filename)
print(f"Model saved to {model_filename}")

# To load the model later:
loaded_model = load(model_filename)
print("Model loaded successfully.")

# You can now use loaded_model to make predictions:
# loaded_y_pred = loaded_model.predict(X_test)
# loaded_y_pred_proba = loaded_model.predict_proba(X_test)[:, 1]








# --- 6. GUI for Showing the Model ---
print("\n--- 6. GUI for Showing the Model ---")

def predict_stroke():
    try:
        gender = gender_var.get()
        age = float(age_entry.get())
        hypertension = int(hypertension_var.get())
        heart_disease = int(heart_disease_var.get())
        ever_married = married_var.get()
        work_type = work_type_var.get()
        residence_type = residence_var.get()
        avg_glucose_level = float(glucose_entry.get())
        bmi = float(bmi_entry.get())
        smoking_status = smoking_var.get()

        # Create a DataFrame from the input features (order must match training data)
        input_data = pd.DataFrame({
            'age': [age],
            'avg_glucose_level': [avg_glucose_level],
            'bmi': [bmi],
            'gender_Female': [1 if gender == 'Female' else 0],
            'gender_Male': [1 if gender == 'Male' else 0],
            'gender_Other': [1 if gender == 'Other' else 0],
            'ever_married_No': [1 if ever_married == 'No' else 0],
            'ever_married_Yes': [1 if ever_married == 'Yes' else 0],
            'work_type_Govt_job': [1 if work_type == 'Govt_job' else 0],
            'work_type_Never_worked': [1 if work_type == 'Never_worked' else 0],
            'work_type_Private': [1 if work_type == 'Private' else 0],
            'work_type_Self-employed': [1 if work_type == 'Self-employed' else 0],
            'work_type_children': [1 if work_type == 'children' else 0],
            'Residence_type_Rural': [1 if residence_type == 'Rural' else 0],
            'Residence_type_Urban': [1 if residence_type == 'Urban' else 0],
            'smoking_status_formerly smoked': [1 if smoking_status == 'formerly smoked' else 0],
            'smoking_status_never smoked': [1 if smoking_status == 'never smoked' else 0],
            'smoking_status_smokes': [1 if smoking_status == 'smokes' else 0]
            # Ensure the order and presence of columns match your training data after one-hot encoding
        })

        # Ensure all expected columns are present (handle cases where a category wasn't in training)
        for col in X_train.columns:
            if col not in input_data.columns:
                input_data[col] = 0

        # Make sure the order of columns is correct
        input_data = input_data[X_train.columns]

        # Scale the numerical features using the fitted scaler
        numerical_input = input_data[numerical_cols]
        scaled_input = preprocessor.named_transformers_['num'].transform(numerical_input)
        input_data[numerical_cols] = scaled_input

        # Predict using the loaded model
        prediction = loaded_model.predict(input_data)[0]
        probability = loaded_model.predict_proba(input_data)[0][1] * 100

        result_label.config(text=f"Prediction: {'Stroke' if prediction == 1 else 'No Stroke'}\nProbability of Stroke: {probability:.2f}%")

    except ValueError:
        messagebox.showerror("Error", "Please enter valid numerical values for age, glucose level, and BMI.")
    except Exception as e:
        messagebox.showerror("Error", f"An error occurred: {e}")

# Create the main window
window = tk.Tk()
window.title("Stroke Prediction Model")

# --- Input Fields ---
ttk.Label(window, text="Gender:").grid(row=0, column=0, padx=5, pady=5, sticky="w")
gender_var = ttk.Combobox(window, values=['Male', 'Female', 'Other'])
gender_var.grid(row=0, column=1, padx=5, pady=5, sticky="ew")
gender_var.set('Male')

ttk.Label(window, text="Age:").grid(row=1, column=0, padx=5, pady=5, sticky="w")
age_entry = ttk.Entry(window)
age_entry.grid(row=1, column=1, padx=5, pady=5, sticky="ew")

ttk.Label(window, text="Hypertension:").grid(row=2, column=0, padx=5, pady=5, sticky="w")
hypertension_var = ttk.Combobox(window, values=[0, 1])
hypertension_var.grid(row=2, column=1, padx=5, pady=5, sticky="ew")
hypertension_var.set(0)

ttk.Label(window, text="Heart Disease:").grid(row=3, column=0, padx=5, pady=5, sticky="w")
heart_disease_var = ttk.Combobox(window, values=[0, 1])
heart_disease_var.grid(row=3, column=1, padx=5, pady=5, sticky="ew")
heart_disease_var.set(0)

ttk.Label(window, text="Ever Married:").grid(row=4, column=0, padx=5, pady=5, sticky="w")
married_var = ttk.Combobox(window, values=['Yes', 'No'])
married_var.grid(row=4, column=1, padx=5, pady=5, sticky="ew")
married_var.set('Yes')

ttk.Label(window, text="Work Type:").grid(row=5, column=0, padx=5, pady=5, sticky="w")
work_type_var = ttk.Combobox(window, values=['Private', 'Self-employed', 'Govt_job', 'children', 'Never_worked'])
work_type_var.grid(row=5, column=1, padx=5, pady=5, sticky="ew")
work_type_var.set('Private')

ttk.Label(window, text="Residence Type:").grid(row=6, column=0, padx=5, pady=5, sticky="w")
residence_var = ttk.Combobox(window, values=['Urban', 'Rural'])
residence_var.grid(row=6, column=1, padx=5, pady=5, sticky="ew")
residence_var.set('Urban')

ttk.Label(window, text="Avg. Glucose Level:").grid(row=7, column=0, padx=5, pady=5, sticky="w")
glucose_entry = ttk.Entry(window)
glucose_entry.grid(row=7, column=1, padx=5, pady=5, sticky="ew")

ttk.Label(window, text="BMI:").grid(row=8, column=0, padx=5, pady=5, sticky="w")
bmi_entry = ttk.Entry(window)
bmi_entry.grid(row=8, column=1, padx=5, pady=5, sticky="ew")

ttk.Label(window, text="Smoking Status:").grid(row=9, column=0, padx=5, pady=5, sticky="w")
smoking_var = ttk.Combobox(window, values=['never smoked', 'formerly smoked', 'smokes', 'Unknown'])
smoking_var.grid(row=9, column=1, padx=5, pady=5, sticky="ew")
smoking_var.set('never smoked')

# --- Prediction Button ---
predict_button = ttk.Button(window, text="Predict Stroke", command=predict_stroke)
predict_button.grid(row=10, column=0, columnspan=2, padx=5, pady=10)

# --- Result Label ---
result_label = ttk.Label(window, text="")
result_label.grid(row=11, column=0, columnspan=2, padx=5, pady=5)

window.mainloop()











'''# Visualize the distribution of the target variable
plt.figure(figsize=(6, 4))
sns.countplot(x='stroke', data=data)
plt.title('Distribution of Stroke Cases')
plt.xlabel('Stroke (0: No, 1: Yes)')
plt.ylabel('Count')
plt.show()

# Visualize relationships between numerical features and stroke
numerical_features = data.select_dtypes(include=np.number).columns.drop('stroke')
for feature in numerical_features:
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='stroke', y=feature, data=data)
    plt.title(f'{feature} vs. Stroke')
    plt.xlabel('Stroke (0: No, 1: Yes)')
    plt.ylabel(feature)
    plt.show()

# Visualize relationships between categorical features and stroke
categorical_features = data.select_dtypes(include='object').columns
for feature in categorical_features:
    plt.figure(figsize=(8, 6))
    sns.countplot(x=feature, hue='stroke', data=data)
    plt.title(f'{feature} vs. Stroke')
    plt.xlabel(feature)
    plt.ylabel('Count')
    plt.legend(title='Stroke', labels=['No', 'Yes'])
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# Correlation heatmap of numerical features
correlation_matrix = data[numerical_features.tolist() + ['stroke']].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Numerical Features and Stroke')
plt.show()

'''
