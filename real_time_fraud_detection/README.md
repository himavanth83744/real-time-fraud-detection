# Real-Time Online Fraud Detection System

A beginner-friendly college project prototype built with Python, Streamlit and Isolation Forest.

## 1. Requirements
- Python 3.10 or newer
- VS Code
- Internet connection for installing packages

## 2. Open the project
Open this folder in VS Code. In the terminal, create and activate a virtual environment:

### Windows PowerShell
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:
```bat
.venv\Scripts\activate.bat
```

## 3. Install libraries
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Generate sample data and train the model
```bash
python generate_data.py
python train_model.py
```

## 5. Start the application
```bash
streamlit run app.py
```
Streamlit normally opens the app in your browser at `http://localhost:8501`.

## 6. Try a sample transaction
Try a regular-looking transaction:
- Amount: 800
- Hour: 14
- Distance: 3 km
- Transactions in last hour: 1
- Merchant risk: 0.15
- Unrecognized device: No

Then try a more unusual pattern:
- Amount: 85000
- Hour: 2
- Distance: 600 km
- Transactions in last hour: 12
- Merchant risk: 0.95
- Unrecognized device: Yes

The model's result can vary because anomaly detection is based on learned patterns. Do not interpret its output as a guaranteed fraud decision.

## Project structure
```text
real_time_fraud_detection/
├── app.py
├── generate_data.py
├── train_model.py
├── predict.py
├── requirements.txt
├── README.md
├── data/
└── models/
```

## Dataset note
The included generator creates synthetic data for learning and demonstration. It is not actual cardholder data and should not be presented as real banking data. For an academic evaluation, replace it with an appropriately licensed public dataset and report its limitations.
