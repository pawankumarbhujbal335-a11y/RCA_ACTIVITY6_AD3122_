# Universal ML Prediction Web App

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run: `pip install -r requirements.txt`
4. Run: `streamlit run app.py`
5. Open the local URL shown by Streamlit (usually http://localhost:8501).

## How to use
1. Upload a labelled CSV dataset.
2. Select the target column (the value you want to predict).
3. Choose Classification for categories (Yes/No, churn/not churn) or Regression for numeric values (price, salary, score).
4. Select input columns and click Train.
5. Compare model scores.
6. Upload a second CSV containing the same input columns but no target column to get batch predictions and download results. Or use the single-row prediction form.

## Models
Classification: Logistic Regression, Decision Tree, Random Forest, KNN.
Regression: Linear Regression, Decision Tree Regressor, Random Forest Regressor.

## Important limitations
- This is a general-purpose starter app for **tabular supervised learning**, not literally every dataset or every ML task.
- Training data must contain a target/answer column. Unlabelled data cannot train a supervised prediction model.
- Images, audio, text-only NLP, time-series forecasting, clustering, and very large datasets need specialized workflows.
- Clean column names and meaningful labels help. Remove ID columns and data leakage columns where appropriate.
- Metrics vary by dataset. Accuracy alone can be misleading for imbalanced classes.
