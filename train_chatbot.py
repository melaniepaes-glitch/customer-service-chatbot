import json
import pickle
import numpy as np

from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import SGD

from preprocess import tokenize, lemmatize_words



# Load intents

with open(
    "data/intents.json",
    encoding="utf-8"
) as file:

    intents = json.load(file)



words = []
classes = []
documents = []


for intent in intents["intents"]:

    tag = intent["tag"]

    classes.append(tag)


    for pattern in intent["patterns"]:

        word_list = tokenize(pattern)

        words.extend(word_list)

        documents.append(
            (
                word_list,
                tag
            )
        )



words = lemmatize_words(words)

words = sorted(set(words))

classes = sorted(set(classes))



training = []

output_empty = [
    0
] * len(classes)



for document in documents:

    bag = []

    pattern_words = document[0]

    pattern_words = lemmatize_words(pattern_words)


    for word in words:

        if word in pattern_words:
            bag.append(1)

        else:
            bag.append(0)



    output_row = list(output_empty)

    output_row[
        classes.index(document[1])
    ] = 1


    training.append(
        [
            bag,
            output_row
        ]
    )



training = np.array(
    training,
    dtype=object
)



X = np.array(
    list(training[:,0])
)


y = np.array(
    list(training[:,1])
)



model = Sequential()

model.add(
    Dense(
        128,
        input_shape=(len(X[0]),),
        activation="relu"
    )
)

model.add(
    Dropout(0.5)
)


model.add(
    Dense(
        64,
        activation="relu"
    )
)


model.add(
    Dropout(0.5)
)


model.add(
    Dense(
        len(y[0]),
        activation="softmax"
    )
)



sgd = SGD(
    learning_rate=0.01,
    momentum=0.9,
    nesterov=True
)


model.compile(
    loss="categorical_crossentropy",
    optimizer=sgd,
    metrics=["accuracy"]
)



model.fit(
    X,
    y,
    epochs=200,
    batch_size=5,
    verbose=1
)



model.save(
    "models/chatbot_model.keras"
)



pickle.dump(
    words,
    open(
        "models/words.pkl",
        "wb"
    )
)


pickle.dump(
    classes,
    open(
        "models/classes.pkl",
        "wb"
    )
)



print("Training completed successfully!")
print("Vocabulary Size:", len(words))
print("Intent Classes:", len(classes))