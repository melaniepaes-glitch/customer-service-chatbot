import random
import json
import pickle
import numpy as np
import tkinter as tk
from tkinter import scrolledtext

from tensorflow.keras.models import load_model

from preprocess import bag_of_words


# -----------------------------
# Load Model and Data
# -----------------------------

model = load_model(
    "models/chatbot_model.keras"
)


words = pickle.load(
    open(
        "models/words.pkl",
        "rb"
    )
)


classes = pickle.load(
    open(
        "models/classes.pkl",
        "rb"
    )
)


with open(
    "data/intents.json",
    encoding="utf-8"
) as file:
    intents = json.load(file)



# -----------------------------
# Predict Intent
# -----------------------------

def predict_intent(sentence):

    bow = bag_of_words(
        sentence,
        words
    )

    result = model.predict(
        np.array([bow]),
        verbose=0
    )[0]


    confidence = max(result)

    if confidence < 0.50:
        return "fallback"


    index = np.argmax(result)

    return classes[index]



# -----------------------------
# Get Response
# -----------------------------

def get_response(intent):

    for item in intents["intents"]:

        if item["tag"] == intent:

            return random.choice(
                item["responses"]
            )

    return "Sorry, I did not understand."



# -----------------------------
# Send Message
# -----------------------------

def send_message():

    user_message = entry_box.get()

    if user_message.strip() == "":
        return


    chat_window.insert(
        tk.END,
        "You: " + user_message + "\n\n"
    )


    intent = predict_intent(
        user_message
    )


    response = get_response(
        intent
    )


    chat_window.insert(
        tk.END,
        "Bot: " + response + "\n\n"
    )


    entry_box.delete(
        0,
        tk.END
    )


    chat_window.yview(
        tk.END
    )



# -----------------------------
# GUI Window
# -----------------------------

window = tk.Tk()

window.title(
    "Customer Service Chatbot"
)

window.geometry(
    "600x600"
)


title = tk.Label(
    window,
    text="🤖 Customer Service Chatbot",
    font=("Arial", 16, "bold")
)

title.pack(
    pady=10
)



chat_window = scrolledtext.ScrolledText(
    window,
    wrap=tk.WORD,
    width=70,
    height=25,
    font=("Arial", 11)
)

chat_window.pack(
    padx=10,
    pady=10
)



entry_box = tk.Entry(
    window,
    width=50,
    font=("Arial", 12)
)

entry_box.pack(
    side=tk.LEFT,
    padx=10,
    pady=10
)



send_button = tk.Button(
    window,
    text="Send",
    command=send_message,
    font=("Arial", 11)
)

send_button.pack(
    side=tk.RIGHT,
    padx=10,
    pady=10
)



chat_window.insert(
    tk.END,
    "Bot: Hello! How can I assist you today?\n\n"
)



window.mainloop()