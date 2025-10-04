# Obesity Classification API (Flask)

## Description
This is a Flask-based API that classifies obesity levels using the Kaggle Obesity dataset.  
It allows you to upload datasets, train a machine learning model, test it, and predict obesity levels for new data points.

Built with: **Python**, **Flask**, **pandas**, **scikit-learn**.

---

## Project Structure

POSTMAN/                  
├── README.md             
├── requirements.txt      
├── sample_data/          
│   ├── train.csv
│   └── test.csv


## Endpoints

| Route        | Method | Description |
|-------------|--------|-------------|
| `/upload`   | POST   | Upload CSV dataset. Include target column as `target`. |
| `/train`    | POST   | Train model on uploaded dataset. Returns Accuracy, Precision, Recall, F1-score. |
| `/test`     | POST   | Evaluate trained model on test data. Returns metrics. |
| `/predict`  | POST   | Predict obesity level for a single JSON input. |

---

## How to Run

1. Create and activate a virtual environment:  
```bash
1.1.python -m venv venv:-
# Windows: venv\Scripts\activate
# Linux/Mac: source venv/bin/activate

1.2.Install dependencies:-
pip install -r requirements.txt
# Or on Anaconda/Windows: conda install scikit-learn=1.5.2

1.3.Run the Flask server:-
python app.py
