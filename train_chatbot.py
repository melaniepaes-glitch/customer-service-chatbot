"""Train the intent-classification chatbot model.

Run from any directory with: python train_chatbot.py
"""

from __future__ import annotations

import json
import pickle
import random
from pathlib import Path

import nltk
import numpy as np
from nltk.stem import WordNetLemmatizer
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "intents.json"
MODELS_DIR = BASE_DIR / "models"
IGNORE_TOKENS = {"?", "!", ".", ","}


def ensure_nltk_data() -> None:
    """Download the tokenizer and WordNet data if this machine lacks them."""
    for package in ("punkt", "punkt_tab", "wordnet", "omw-1.4"):
        try:
            nltk.download(package, quiet=True)
        except Exception as exc:
            raise RuntimeError(f"Could not download required NLTK resource: {package}") from exc


def normalize(tokens: list[str], lemmatizer: WordNetLemmatizer) -> list[str]:
    return [
        lemmatizer.lemmatize(token.lower())
        for token in tokens
        if token not in IGNORE_TOKENS
    ]


def main() -> None:
    ensure_nltk_data()
    MODELS_DIR.mkdir(exist_ok=True)

    with DATA_FILE.open(encoding="utf-8") as file:
        intents = json.load(file)

    lemmatizer = WordNetLemmatizer()
    words: list[str] = []
    classes: list[str] = []
    documents: list[tuple[list[str], str]] = []

    for intent in intents["intents"]:
        tag = intent["tag"]
        classes.append(tag)
        for pattern in intent["patterns"]:
            tokens = nltk.word_tokenize(pattern)
            words.extend(normalize(tokens, lemmatizer))
            documents.append((tokens, tag))

    words = sorted(set(words))
    classes = sorted(set(classes))

    training: list[tuple[list[int], list[int]]] = []
    for tokens, tag in documents:
        token_set = set(normalize(tokens, lemmatizer))
        bag = [int(word in token_set) for word in words]
        output = [0] * len(classes)
        output[classes.index(tag)] = 1
        training.append((bag, output))

    random.shuffle(training)
    train_x = np.array([item[0] for item in training], dtype=np.float32)
    train_y = np.array([item[1] for item in training], dtype=np.float32)

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(len(words),)),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(len(classes), activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_x, train_y, epochs=200, batch_size=5, verbose=1)

    model.save(MODELS_DIR / "chatbot_model.keras")
    with (MODELS_DIR / "words.pkl").open("wb") as file:
        pickle.dump(words, file)
    with (MODELS_DIR / "classes.pkl").open("wb") as file:
        pickle.dump(classes, file)

    print(f"Training complete. Saved model files in: {MODELS_DIR}")


if __name__ == "__main__":
    main()
