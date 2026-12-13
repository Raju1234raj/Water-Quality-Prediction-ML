# Water Quality Prediction and Analysis Using Machine Learning

A machine learning-based project that analyzes water quality parameters and predicts whether water is potable or non-potable. The project includes data preprocessing, exploratory data analysis, machine learning model comparison, and an interactive Streamlit dashboard.

## Project Overview

Water quality is an important factor in determining whether water is suitable for consumption. This project uses machine learning algorithms to analyze different water quality parameters and predict water potability.

The system uses a dataset containing water quality measurements and trains multiple classification models to predict the target variable.

**Note:** This project is developed for educational and analytical purposes. Predictions cannot replace professional laboratory testing or official drinking-water safety assessments.

## Features

- Water quality dataset analysis
- Data cleaning and preprocessing
- Handling missing values using median imputation
- Exploratory Data Analysis (EDA)
- Data visualization
- Machine learning model training
- Model performance comparison
- Feature importance analysis
- Interactive Streamlit dashboard
- Water potability prediction
- Prediction history with CSV download
- Dark-themed user interface

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning |
| Joblib | Model saving and loading |
| Streamlit | Web application |
| Jupyter Notebook | Data analysis |

## Dataset Description

The dataset contains the following water quality parameters:

| Parameter | Description |
|---|---|
| pH | Acidity or alkalinity of water |
| Hardness | Calcium and magnesium concentration |
| Solids | Total dissolved solids |
| Chloramines | Chloramine concentration |
| Sulfate | Sulfate concentration |
| Conductivity | Electrical conductivity |
| Organic Carbon | Organic carbon concentration |
| Trihalomethanes | Trihalomethane concentration |
| Turbidity | Water cloudiness |
| Potability | Target variable |

**Target Variable:**
- `0` – Non-Potable Water
- `1` – Potable Water

## Machine Learning Algorithms

The following classification algorithms were implemented and evaluated:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Improved Random Forest Classifier

## Model Performance

The models were evaluated using accuracy, precision, recall, and F1-score.

| Model | Accuracy | Potable Precision | Potable Recall | Potable F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 61% | 0.00% | 0.00% | 0.00% |
| Decision Tree | 60% | 48.13% | 45.31% | 46.68% |
| Random Forest | 65% | 64.84% | 32.42% | 43.23% |
| Improved Random Forest | 65% | 56.22% | 47.66% | 51.59% |

The Improved Random Forest achieved the highest F1-score for the potable class among the evaluated models.

## Project Structure

```text
Water_Quality_Prediction/
│
├── dataset/
│   └── water_potability.xlsx
│
├── notebooks/
│   └── Water_Quality_Analysis.ipynb
│
├── models/
│   ├── best_model.pkl
│   ├── improved_random_forest.pkl
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   └── final_model_comparison.csv
│
├── app/
│   └── app.py
│
├── visualizations/
│
├── .streamlit/
│   └── config.toml
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Water_Quality_Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
python -m streamlit run app/app.py
```

The application will open in your browser.

## Application Modules

- **Dashboard:** Displays project information and key statistics.
- **Water Prediction:** Accepts water quality parameters and generates a prediction.
- **Model Performance:** Displays machine learning evaluation results.
- **Prediction History:** Displays previous predictions during the current session and provides CSV download.
- **About Project:** Provides information about the project and its technologies.

## Future Scope

- Improve prediction performance through hyperparameter tuning.
- Explore additional machine learning algorithms.
- Integrate real-time water quality sensor data.
- Develop a mobile-friendly application.
- Use larger and more diverse water quality datasets.
- Improve model validation and reliability.

## Disclaimer

This project is developed for academic and educational purposes only. Machine learning predictions are not a guarantee of drinking-water safety. Actual water quality and potability must be confirmed through appropriate laboratory testing and official standards.

## Author

**Rajendrasingh Rajpurohit**

TY B.Sc. Computer Science

VOIS AICTE Major Internship Project

**Project
