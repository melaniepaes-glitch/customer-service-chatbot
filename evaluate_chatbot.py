"""Evaluate the trained intent classifier on sentences it was NOT trained on.

Run after training:  python evaluate_chatbot.py
The test sentences below are reworded and do not appear in data/intents.json.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# Importing chatbot loads the trained model, vocabulary and class list.
from chatbot import CLASSES, MODEL, bag_of_words

BASE_DIR = Path(__file__).resolve().parent

TEST_SET = {
    "greeting": ["Hey there", "Good afternoon hello", "Hi, I need some help"],
    "order_status": ["Where is my package?", "I want to track my order", "When will my order be delivered?"],
    "shipping": ["How long does delivery take?", "What shipping options do you have?", "Is express shipping available?"],
    "return_refund": ["I would like to return this item", "Can I get a refund?", "The item I received is damaged"],
    "cancel_order": ["I want to cancel my order", "Please cancel my purchase", "Can I stop an order?"],
    "payment": ["My payment did not work", "Which payment methods can I use?", "I think I was charged twice"],
    "account": ["I lost my password", "I cannot log in to my account", "How do I change my email?"],
    "human_handoff": ["I want to talk to a person", "Let me speak to an agent", "I need human support"],
    "complaint": ["I want to make a complaint", "This service is terrible", "I am very unhappy"],
    "hours": ["What time are you open?", "What are your support hours?", "Is support open on Friday?"],
    "thanks": ["Thank you so much", "Thanks, that was helpful", "Many thanks"],
    "goodbye": ["Goodbye for now", "Bye for now", "See you soon"],
}


def main() -> None:
    intents = json.loads((BASE_DIR / "data" / "intents.json").read_text(encoding="utf-8"))["intents"]
    known = {intent["tag"] for intent in intents}
    missing = known - set(TEST_SET)
    if missing:
        print(f"Note: no test sentences for intents: {sorted(missing)}")

    correct = total = 0
    per_intent = defaultdict(lambda: [0, 0])  # intent -> [correct, total]
    errors = []

    for expected, sentences in TEST_SET.items():
        for sentence in sentences:
            probs = MODEL.predict(np.array([bag_of_words(sentence)]), verbose=0)[0]
            predicted = CLASSES[int(np.argmax(probs))]
            confidence = float(np.max(probs))
            total += 1
            per_intent[expected][1] += 1
            if predicted == expected:
                correct += 1
                per_intent[expected][0] += 1
            else:
                errors.append((sentence, expected, predicted, confidence))

    print(f"\nHeld-out test accuracy: {correct}/{total} = {correct / total:.1%}\n")
    print("Per-intent accuracy:")
    for intent in sorted(per_intent):
        right, count = per_intent[intent]
        print(f"  {intent:<15} {right}/{count}")
    if errors:
        print("\nMisclassified sentences:")
        for sentence, expected, predicted, confidence in errors:
            print(f"  '{sentence}' -> predicted {predicted} ({confidence:.2f}), expected {expected}")


if __name__ == "__main__":
    main()
