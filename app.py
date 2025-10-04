import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
from flask import Flask, request, jsonify
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

app = Flask(__name__)

df = None
model = None
target_column = None
feature_columns = None
le_gender = None
le_target = None
X_train, X_test, y_train, y_test = None, None, None, None  # Store split data


@app.route("/upload", methods=["POST"])
def upload_dataset():
    global df, target_column, feature_columns, le_gender, le_target
    file = request.files.get("file")
    target_column = request.form.get("target")

    if not file or not target_column:
        return jsonify({"error": "Dataset not uploaded or target column missing"}), 400

    df = pd.read_csv(file)

    if target_column not in df.columns:
        return jsonify({"error": "Target column not found in dataset"}), 400

    # Encode Gender if present
    if "Gender" in df.columns:
        le_gender = LabelEncoder()
        df["Gender"] = le_gender.fit_transform(df["Gender"])

    # Encode target column
    le_target = LabelEncoder()
    df[target_column] = le_target.fit_transform(df[target_column])

    feature_columns = df.drop([target_column, "ID"], axis=1, errors="ignore").columns.tolist()

    return jsonify({
        "message": "Dataset uploaded successfully",
        "columns": df.columns.tolist()
    })


@app.route("/train", methods=["POST"])
def train_model():
    global model, df, target_column, feature_columns
    global X_train, X_test, y_train, y_test

    if df is None or target_column is None:
        return jsonify({"error": "Dataset not uploaded or target column missing"}), 400

    X = df[feature_columns]
    y = df[target_column]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Predictions on test data
    y_pred = model.predict(X_test)

    # Scores
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    return jsonify({
        "message": "Model trained successfully",
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4)
    })


@app.route("/test", methods=["POST"])
def test_model():
    global model, X_test, y_test
    if model is None:
        return jsonify({"error": "Model not trained yet"}), 400

    if X_test is None or y_test is None:
        return jsonify({"error": "No test data available"}), 400

    y_pred = model.predict(X_test)

    # Classification metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    return jsonify({
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4)
    })


@app.route("/predict", methods=["POST"])
def predict():
    global model, feature_columns, le_gender, le_target
    if model is None:
        return jsonify({"error": "Model not trained yet"}), 400

    data = request.get_json()
    if not data:
        return jsonify({"error": "No input data provided"}), 400

    try:
        # Encode gender if present
        if "Gender" in data and le_gender is not None:
            data["Gender"] = le_gender.transform([data["Gender"]])[0]

        # Drop ID if present
        if "ID" in data:
            data.pop("ID")

        input_df = pd.DataFrame([data], columns=feature_columns)
        prediction = model.predict(input_df)[0]

        # Decode target back to original label
        prediction_label = le_target.inverse_transform([prediction])[0]

        return jsonify({"prediction": prediction_label})

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
