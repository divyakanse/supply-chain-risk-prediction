
# Supply Chain Risk & Shipment Delay Prediction

## 1. Dataset
Download the DataCo SMART Supply Chain dataset from:
https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis

Extract the CSV and place `DataCoSupplyChainDataset.csv` in this project root (same level as `train_model.py`).

## 2. Create environment (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 3. Train and evaluate models
```powershell
python train_model.py
```
This compares Logistic Regression, Random Forest, and Extra Trees using a stratified 80/20 train/test split. It saves the best F1-score model, comparison CSV, form configuration, and confusion matrix under `models/`.

## 4. Run the web app
```powershell
streamlit run app.py
```

## Important notes
- Target: `Late_delivery_risk` (0 = on time, 1 = delayed).
- The model intentionally excludes actual delivery outcomes and post-delivery fields to reduce target leakage.
- Risk bands (under 30%, 30–70%, 70%+) are illustrative thresholds for this academic demo. They should be validated before real operational use.
- Model scores are not guaranteed; report the metrics printed by your own run.

# supply-chain-risk-prediction
Machine Learning project for supply chain risk and shipment delay prediction using Python and Streamlit.

