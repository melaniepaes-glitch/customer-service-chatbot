# Python intent chatbot

This is a runnable customer-service chatbot based on the supplied handout. It uses NLTK lemmatization, Bag of Words features, a TensorFlow/Keras classifier, JSON intent data, and a Tkinter interface. It routes messages about orders, shipping, returns, billing, account access, complaints, and human support.

## Run it

1. In this folder, create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Train the model. The first run downloads necessary NLTK resources:

   ```powershell
   python train_chatbot.py
   ```

4. Start either interface:

   ```powershell
   python chatbot.py
   python chatbot_gui.py
   ```

Add patterns and responses in `data/intents.json`, then retrain to incorporate them.

## Demo order tracking

After training, try `Where is my order ORD-1002?`. The built-in records are demonstrations only; a production chatbot should use an authenticated server-side order API and must never expose customer data or request passwords, CVVs, or complete card numbers.

## TensorFlow installation troubleshooting (Windows)

If installation reports a long-path error, enable Windows long-path support and restart before reinstalling. If `python train_chatbot.py` raises `ModuleNotFoundError: No module named 'tensorflow.python'`, TensorFlow was only partially installed. A `SyntaxError` inside `matplotlib/pyplot.py` at a `from __future__ import` line likewise indicates a corrupted global package. Do not edit `site-packages` or reuse that environment; create a fresh one in a short path:

```powershell
deactivate
py -3.13 -m venv C:\venvs\chatbot-clean
C:\venvs\chatbot-clean\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-cache-dir -r requirements.txt
python -c "import sys; print(sys.executable)"
python -c "import tensorflow as tf; print(tf.__version__)"
```

The executable command must point to `C:\venvs\chatbot-clean`, not a Microsoft Store `LocalCache` path. If the import still fails, check that the project folder does not contain a `tensorflow.py`, `matplotlib.py`, `tensorflow` folder, or `matplotlib` folder that could shadow an installed package.
