# 🤖 Customer Service Chatbot Using NLP and Deep Learning

## Project Overview

This project implements an intelligent **Customer Service Chatbot** using **Natural Language Processing (NLP)** and a **Neural Network model**.

The chatbot understands customer questions, classifies user intent, and provides appropriate responses for common customer service scenarios such as:

* Account registration
* Login issues
* Password reset
* Order tracking
* Refund requests
* Product information
* Technical support
* Customer complaints

The chatbot provides both:

* Command-line interaction
* Desktop GUI interface using Tkinter

---

# Features

✅ NLP-based text processing
✅ Tokenization and lemmatization
✅ Intent classification using Deep Learning
✅ 25 customer service intents
✅ 250+ training phrases
✅ Neural Network model using TensorFlow/Keras
✅ GUI chatbot application
✅ Unknown question handling
✅ Easy to train with new data

---

# Technologies Used

## Programming Language

* Python 3.13

## Libraries

* TensorFlow
* Keras
* NLTK
* NumPy
* Scikit-learn
* Tkinter

---

# Project Structure

```
chatbot_project/

│
├── data/
│   └── intents.json
│
├── models/
│   ├── chatbot_model.keras
│   ├── words.pkl
│   └── classes.pkl
│
├── screenshots/
│
├── docs/
│
├── preprocess.py
├── train_chatbot.py
├── chatbot.py
├── chatbot_gui.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Installation Instructions

## 1. Clone Repository

```bash
git clone <your-github-repository-url>
```

Move into the project folder:

```bash
cd chatbot_project
```

---

## 2. Create Virtual Environment

Windows:

```bash
python -m venv env
```

Activate:

```bash
env\Scripts\activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Download NLTK Data

Open Python:

```bash
python
```

Run:

```python
import nltk

nltk.download("punkt")
nltk.download("wordnet")
nltk.download("omw-1.4")
```

---

# Train the Chatbot Model

Run:

```bash
python train_chatbot.py
```

Successful output:

```
Training completed successfully!

Vocabulary Size : XXX
Intent Classes  : 25

Model saved:
models/chatbot_model.keras
```

---

# Run Chatbot (Terminal Version)

```bash
python chatbot.py
```

Example:

```
You: Where is my order?

Bot:
Please provide your order number to check the delivery status.
```

---

# Run GUI Version

```bash
python chatbot_gui.py
```

A desktop chatbot window will open.

---

# NLP Workflow

```
User Input
     |
     ↓
Tokenization
     |
     ↓
Lemmatization
     |
     ↓
Bag of Words
     |
     ↓
Neural Network Model
     |
     ↓
Intent Prediction
     |
     ↓
Response Generation
```

---

# Model Architecture

The chatbot uses a feed-forward neural network:

Input Layer

↓

Dense Layer (128 neurons)

↓

Dropout Layer

↓

Dense Layer (64 neurons)

↓

Dropout Layer

↓

Output Layer (Softmax)

---

# Future Improvements

Possible enhancements:

* Add voice interaction
* Connect chatbot with database
* Add authentication system
* Deploy using Flask/FastAPI
* Integrate with websites
* Use transformer-based models

---

# Author

Customer Service Chatbot Project

Built using Python, NLP, TensorFlow, and Deep Learning.
