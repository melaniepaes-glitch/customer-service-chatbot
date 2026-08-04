import random
import json
import pickle
import numpy as np

from tensorflow.keras.models import load_model

from preprocess import bag_of_words



# Load chatbot model

model = load_model(
    "models/chatbot_model.keras"
)



# Load words and classes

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



# Load intents

with open(
    "data/intents.json",
    encoding="utf-8"
) as file:

    intents = json.load(file)



def predict_intent(sentence):

    """
    Predict user intent
    """

    bow = bag_of_words(
        sentence,
        words
    )


    result = model.predict(
        np.array(
            [bow]
        ),
        verbose=0
    )[0]


    confidence = max(result)

    intent_index = np.argmax(result)

    intent = classes[intent_index]


    if confidence < 0.50:

        return "fallback"


    return intent



def get_response(intent):

    """
    Return chatbot response
    """

    for item in intents["intents"]:

        if item["tag"] == intent:

            return random.choice(
                item["responses"]
            )



def chatbot():

    print("=" * 55)

    print(
        "🤖 Customer Service Chatbot"
    )

    print(
        "Type 'quit' to exit"
    )

    print("=" * 55)



    while True:


        user_input = input(
            "\nYou: "
        )


        if user_input.lower() in [
            "quit",
            "exit",
            "bye"
        ]:

            print(
                "Bot: Thank you for contacting us. Goodbye!"
            )

            break



        intent = predict_intent(
            user_input
        )


        response = get_response(
            intent
        )


        print(
            "Bot:",
            response
        )



if __name__ == "__main__":

    chatbot()