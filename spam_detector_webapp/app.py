from flask import Flask, request, render_template
import joblib

app = Flask(__name__)
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    transformed_message = vectorizer.transform([message])
    prediction = model.predict(transformed_message)
    return render_template('index.html', prediction_text='Spam' if prediction[0] else 'Not Spam')

if __name__ == "__main__":
    app.run(debug=True)
















