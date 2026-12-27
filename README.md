# House Price Prediction System Using Linear Regression

An end-to-end Machine Learning web application that predicts residential house prices from `Housing.csv` using a Scikit-learn Linear Regression pipeline and a Streamlit dashboard.

## Project Structure

```
.
├── Housing.csv          # Housing dataset
├── train_model.py       # Data inspection, preprocessing, training, and evaluation
├── app.py               # Streamlit web application
├── house_model.pkl      # Saved preprocessing + Linear Regression pipeline
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

## Setup and Execution

1. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

2. **Train and save the model**

   ```bash
   python train_model.py
   ```

3. **Run the Streamlit web application**

   ```bash
   streamlit run app.py
   ```

## Features

- **Home Dashboard**: Project overview, dataset summary, and model performance snapshot.
- **House Price Prediction**: Dynamic input form generated from the dataset features with instant price prediction.
- **Data Analysis**: Dataset preview, missing value report, statistical summary, price distribution, correlation heatmap, and feature scatter plot.
- **Model Performance**: MAE, MSE, RMSE, R² metrics, Actual vs Predicted plot, and Residual plot.
