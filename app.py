from flask import Flask, render_template, request
import threading
import pickle

app = Flask(__name__)

with open("vectorizer.pkl","rb") as f:
    vectorizer = pickle.load(f)

with open("sentiment_model.pkl","rb") as f:
    log_reg_model = pickle.load(f)

with open("nb_model.pkl","rb") as f:
    nb_model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    user_text = request.form["feedback"].strip()
    model_choice = request.form.get("model")

    if not user_text:
        return render_template(
            "index.html",
            prediction="Please enter valid input",
            feedback=user_text
        )

    text_vector = vectorizer.transform([user_text])

    if model_choice == "nb":
        prediction = nb_model.predict(text_vector)[0]
        model_used = "Naive Bayes"
    else:
        prediction = log_reg_model.predict(text_vector)[0]
        model_used = "Logistic Regression"

    return render_template(
        "index.html",
        prediction=prediction,
        feedback=user_text,
        model_used=model_used
    )


if __name__ == "__main__":
    app.run(debug=True)