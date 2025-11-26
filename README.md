# California House Price Predictor (Regression)

## Project Overview
This repository contains the full solution for a **Machine Learning project** focusing on **Regression analysis** to predict median house values in California block groups.

The project follows a professional **MLOps workflow**: Data Analysis, Model Competition, Selection of the Best Algorithm, and **Deployment** as a user-friendly web application.

This project trains regression models on the California Housing dataset (from `sklearn.datasets`) and deploys a Streamlit app that predicts house prices based on input features.

## Goal
To train and deploy a model capable of accurately estimating the **median house price** (in units of $100,000) based on features like **median income, house age, and location**.

## Deployed Application
The final application is hosted using **Streamlit Cloud** and can be accessed here:
[https://ml-house-price-predictor-pprovidence.streamlit.app/]

---

## Model Selection & Results

### The Competition

Several models were trained and evaluated on the test set, including **Linear Regression** (baseline), **Ridge/Lasso** (regularized linear models), and **Random Forest** (non-linear ensemble method).

### The Winner
The **Random Forest Regressor** consistently outperformed the linear models, demonstrating superior ability to capture the complex, non-linear relationships between the input features (like location and income) and the house price.

| Model | Evaluation Metric (RMSE) | Notes |
| :--- | :--- | :--- |
| **Random Forest Regressor** | **~0.49** | **Chosen for Deployment (Best Performance)** |
| Linear Regression | ~0.72 | Used as the performance baseline |

>(**Note**: RMSE is in units of $100,000. An RMSE of 0.49 means an average error of **$49,000**.)

---

## 📁 Repository Contents

| File Name | Description |
| :--- | :--- |
| `README.md` | This file. |
| `app.py` | The complete Streamlit application code for the user interface. |
| `rf_house_model.pkl` | The serialized (saved) trained **Random Forest model**. |
| `requirements.txt` | Lists all necessary Python packages for local and cloud installation. |
| `House_Prices.ipynb` | The Colab notebook containing all the data cleaning, EDA, model training, and competition analysis (Phase 1). |

---

## How to Run Locally
You can run this application on your own machine by following these steps:

 1. **Clone the Repository:**
```bash
git clone [YOUR REPO URL]
cd house-price-predictor
```
2. **Install Dependencies:**
   
   The following packages are required. Use the provided `requirements.txt` file to install them:
```Bash

pip install -r requirements.txt
```
3. **Launch the App:**
   
   Ensure you are in the directory containing `app.py` and run the Streamlit command:

```Bash

streamlit run app.py
```
Your web browser will automatically open to the application interface.
