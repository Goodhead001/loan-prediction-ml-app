import numpy as np
import pickle

from flask import Flask, render_template, request

app = Flask(__name__)

model = pickle.load(open("model.pkl","rb"))

@app.route('/')

def home():
    return render_template("index.html")

@app.route('/predict',methods=['POST'])

def predict():

    features = [float(x) for x in request.form.values()]

    final = np.array(features).reshape(1,-1)

    prediction = model.predict(final)

    if prediction == 1:
        result = "Loan Approved"

    else:
        result = "Loan Rejected"

    return render_template(
    "index.html",
    prediction_text=result)

if __name__ == "__main__":

    app.run(debug=True)