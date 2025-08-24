from flask import Flask, request, jsonify
import joblib
import numpy as np

# Load model
model = joblib.load('iris_model.pkl')

# Initialize Flask app
app = Flask(__name__)

@app.route('/')
def home():
    return "Welcome to the Iris Prediction API 🚀"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    features = np.array(data['features']).reshape(1, -1)
    prediction = model.predict(features)
    return jsonify({'prediction': int(prediction[0])})

# Run app
if __name__ == '__main__':
    app.run(debug=True,host='0.0.0.0')
