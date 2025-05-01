# d-i-e-?
# Stroke Prediction Project

[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![Python](https://img.shields.io/badge/python-3.x-blue.svg)

## Overview

This project implements a machine learning model to predict the likelihood of a person experiencing a stroke based on various health-related features. The core logic is contained within the `stroke_predictor.py` script.  This project also includes a simple Graphical User Interface (GUI) built with Tkinter for making predictions.

## Features

* Predicts the probability of stroke.
* Utilizes a Logistic Regression model from the scikit-learn library.
* Accepts input features such as age, gender, hypertension, heart disease, average glucose level, BMI, and smoking status.
* Provides a clear prediction output (Stroke or No Stroke) along with the probability.
* Includes data preprocessing steps to handle missing values, scale numerical features, and encode categorical features.
* Performs cross-validation to evaluate model performance.
* Provides basic model interpretability through Logistic Regression coefficients.
* Saves and loads the trained model for future use.
* Offers a user-friendly GUI for interactive stroke prediction.

## Getting Started

### Prerequisites

* Python 3.x
* Required Python libraries:
    * pandas
    * numpy
    * scikit-learn
    * matplotlib
    * seaborn
    * joblib
    * tkinter
    * shap (Note: while shap is imported, it's not actively used in the provided code)

    You can install the necessary libraries using pip:

    ```bash
    pip install pandas numpy scikit-learn matplotlib seaborn joblib tkinter
    ```

### Installation

1.  Clone the repository:

    ```bash
    git clone [YOUR_REPOSITORY_URL]  # Replace with your actual repository URL
    cd [YOUR_REPOSITORY_NAME]
    ```

### Usage

1.  Ensure you have the dataset file `stroke_data.csv` in the same directory as the script.
2.  Run the `stroke_predictor.py` script. This will:
    * Perform data loading and preprocessing.
    * Train a Logistic Regression model.
    * Evaluate the model using cross-validation.
    * Provide feature importance based on model coefficients.
    * Save the trained model to `stroke_prediction_model.joblib`.
    * Launch a GUI for interactive predictions.

    ```bash
    python stroke_predictor.py
    ```

3.  **Using the GUI:**
    * Enter the required health information in the provided fields.
    * Click the "Predict Stroke" button.
    * The prediction result (Stroke or No Stroke) and the probability of stroke will be displayed.

## Data

The model was trained on the `stroke_data.csv` dataset. This dataset contains various health indicators and stroke outcomes. The key features include:

* age: Age of the person.
* gender: Gender of the person.
* hypertension: Whether the person has hypertension (0 or 1).
* heart_disease: Whether the person has heart disease (0 or 1).
* ever\_married: Marital status.
* work\_type: Type of work.
* Residence\_type: Type of residence.
* avg\_glucose\_level: Average glucose level.
* bmi: Body Mass Index.
* smoking\_status: Smoking status.
* stroke: Target variable indicating whether the person had a stroke (0 or 1).

## Model

A Logistic Regression model from the scikit-learn library was used for this prediction task. Logistic Regression is suitable for binary classification problems and provides probabilities for the predictions. The model was trained with the 'balanced' class weight to handle potential class imbalance in the data.

## Model Evaluation

The model's performance was evaluated using Stratified K-Fold cross-validation on the training data, with metrics including accuracy and ROC AUC.  The model's performance is also evaluated on the test set using accuracy, classification report, confusion matrix, and ROC AUC.

## Model Interpretability

The script provides basic model interpretability by displaying the coefficients of the Logistic Regression model. These coefficients indicate the direction and magnitude of the impact of each feature on the log-odds of having a stroke.

* Positive coefficients increase the log-odds of stroke.
* Negative coefficients decrease the log-odds of stroke.

## Saving and Loading the Model

The trained Logistic Regression model is saved to a file named `stroke_prediction_model.joblib` using the `joblib` library. This allows the model to be loaded later without retraining. The GUI uses this saved model to make predictions.

## GUI

The project includes a simple GUI built with Tkinter. The GUI allows users to input their health information and receive a stroke prediction.

## Contributing

Contributions are welcome! Please feel free to submit pull requests with improvements or bug fixes. For major changes, please open an issue first to discuss what you would like to change.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details (if you have one).
