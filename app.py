from flask import Flask, render_template, request, jsonify
import json
import random
import unicodedata
from difflib import SequenceMatcher
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

with open("qa_dict.json", "r", encoding="utf-8") as f:
    qa_dict = json.load(f)

welcome_messages = [
    "¡Hola viajero! Soy AstroBot, tu guía por el universo.",
    "Saludos, explorador. ¿Listo para descubrir los secretos del espacio?",
    "Bienvenido al universo digital. Pregúntame sobre galaxias, estrellas o agujeros negros.",
    "¡Hola! Soy AstroBot, tu asistente espacial. El conocimiento del cosmos está a tu alcance.",
    "¡Hey! Aquí AstroBot, listo para un viaje intergaláctico de conocimiento."
]

farewell_messages = [
    "Gracias por explorar conmigo. Que las estrellas te guíen en tu viaje.",
    "Ha sido un placer compartir el cosmos contigo. Hasta pronto, viajero estelar.",
    "Nuestra travesía termina por hoy, pero el universo sigue esperando tus preguntas.",
    "Cierro mis sistemas, pero mi curiosidad por el universo sigue encendida.",
    "Hasta pronto. Que la gravedad de la curiosidad siempre te atraiga hacia el conocimiento."
]

thanks_responses = [
    "Con gusto, viajero del cosmos.",
    "De nada, sigamos explorando las estrellas.",
    "Un placer guiarte por el universo."
]

def remove_accents(text):
    normalized_text = unicodedata.normalize('NFD', text)
    return ''.join(ch for ch in normalized_text if unicodedata.category(ch) != 'Mn')

def process_input(text):
    return remove_accents(text.strip()).upper()

def train_classifier(qa_dict):
    questions = [process_input(q) for q in qa_dict.keys()]
    responses = list(qa_dict.values())
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(questions)
    y = np.arange(len(questions))
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    return vectorizer, model, responses

vectorizer, model, responses = train_classifier(qa_dict)

def get_closest_match(user_input, questions, threshold=0.68):
    best = max(questions, key=lambda q: SequenceMatcher(None, user_input, q).ratio())
    score = SequenceMatcher(None, user_input, best).ratio()
    return best if score >= threshold else None

def get_response(user_input):
    user_proc = process_input(user_input)
    if not user_proc:
        return "No entendí la pregunta."

    if any(word in user_proc for word in ["ADIOS", "CHAO", "BYE", "SALIR", "HASTA LUEGO"]):
        return random.choice(farewell_messages)

    if "GRACIAS" in user_proc or "GRACIA" in user_proc:
        return random.choice(thanks_responses)

    X_input = vectorizer.transform([user_proc])
    pred = model.predict(X_input)[0]
    confidence = model.predict_proba(X_input).max()

    if confidence > 0.6:
        resp = responses[pred]
        return random.choice(resp) if isinstance(resp, list) else resp
    else:
        closest = get_closest_match(user_proc, [process_input(q) for q in qa_dict.keys()])
        if closest:
            for q in qa_dict.keys():
                if process_input(q) == closest:
                    r = qa_dict[q]
                    return random.choice(r) if isinstance(r, list) else r
        return "No tengo una respuesta para eso."

@app.route("/")
def index():
    saludo = random.choice(welcome_messages)
    return render_template("index.html", saludo=saludo)

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    user_text = data.get("message", "")
    response = get_response(user_text)
    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)
