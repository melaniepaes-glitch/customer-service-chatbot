"""Core inference functions for the trained chatbot."""

from __future__ import annotations

import json
import pickle
import random
import re
from pathlib import Path

import nltk
import numpy as np
from nltk.stem import WordNetLemmatizer
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
# A cautious threshold is preferable to a wrong answer about an order or account.
ERROR_THRESHOLD = 0.45
lemmatizer = WordNetLemmatizer()

# Demonstration-only records. Use an authenticated server-side API in production.
DEMO_ORDERS = {
    "ORD-1001": "Your order is being packed and should ship within one business day.",
    "ORD-1002": "Your order shipped today by standard delivery and should arrive in 3 to 5 business days.",
    "ORD-1003": "Your order was delivered. I can help you start a return request if there is a problem.",
}


def _load_resources():
    """Load model assets created by train_chatbot.py."""
    required = [MODELS_DIR / "chatbot_model.keras", MODELS_DIR / "words.pkl", MODELS_DIR / "classes.pkl"]
    if not all(path.exists() for path in required):
        raise FileNotFoundError("Model files are missing. Run 'python train_chatbot.py' first.")
    with (MODELS_DIR / "words.pkl").open("rb") as file:
        words = pickle.load(file)
    with (MODELS_DIR / "classes.pkl").open("rb") as file:
        classes = pickle.load(file)
    with (BASE_DIR / "data" / "intents.json").open(encoding="utf-8") as file:
        intents = json.load(file)
    return words, classes, intents, keras.models.load_model(MODELS_DIR / "chatbot_model.keras")


WORDS, CLASSES, INTENTS, MODEL = _load_resources()


def clean_up_sentence(sentence: str) -> list[str]:
    return [lemmatizer.lemmatize(word.lower()) for word in nltk.word_tokenize(sentence)]


def bag_of_words(sentence: str) -> np.ndarray:
    sentence_words = set(clean_up_sentence(sentence))
    return np.array([int(word in sentence_words) for word in WORDS], dtype=np.float32)


def predict_class(sentence: str) -> list[dict[str, float | str]]:
    probabilities = MODEL.predict(np.array([bag_of_words(sentence)]), verbose=0)[0]
    results = [
        {"intent": CLASSES[index], "probability": float(probability)}
        for index, probability in enumerate(probabilities)
        if probability >= ERROR_THRESHOLD
    ]
    return sorted(results, key=lambda result: float(result["probability"]), reverse=True)


def get_order_status(message: str) -> str:
    """Return a status for the small, clearly labeled demo order dataset."""
    match = re.search(r"\bORD[- ]?(\d{4})\b", message.upper())
    if not match:
        return "Please enter a demo order number such as ORD-1001. Do not share card details, passwords, or other sensitive information."
    order_number = f"ORD-{match.group(1)}"
    return DEMO_ORDERS.get(order_number, f"I could not find {order_number} in this demo. Try ORD-1001, ORD-1002, or ORD-1003.")


def get_response_from_bot(message: str) -> str:
    """Return a response or a safe fallback when confidence is too low."""
    if re.search(r"\bORD[- ]?\d{4}\b", message.upper()):
        return get_order_status(message)

    predictions = predict_class(message)
    if not predictions:
        return ("I'm sorry, I did not understand that. I can help with order tracking, shipping, "
                "returns, billing, account access, or connecting you to support. Please do not share "
                "passwords or payment-card information.")

    tag = str(predictions[0]["intent"])
    if tag == "order_status":
        return get_order_status(message)
    for intent in INTENTS["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])
    return "I'm sorry, I don't have a response for that yet."


if __name__ == "__main__":
    print("Chatbot ready. Type 'quit' to exit.")
    while True:
        message = input("You: ").strip()
        if message.lower() in {"quit", "exit"}:
            break
        if message:
            print("Bot:", get_response_from_bot(message))
