"""Tkinter interface for the chatbot. Train the model before running this file."""

import tkinter as tk
from tkinter import scrolledtext

from chatbot import get_response_from_bot


def send_message(event=None) -> None:
    message = entry.get().strip()
    if not message:
        return
    chat_log.configure(state="normal")
    chat_log.insert(tk.END, f"You: {message}\n")
    chat_log.insert(tk.END, f"Bot: {get_response_from_bot(message)}\n\n")
    chat_log.configure(state="disabled")
    chat_log.see(tk.END)
    entry.delete(0, tk.END)


root = tk.Tk()
root.title("Acme Shop Customer Support")
root.geometry("520x460")
root.minsize(400, 340)

chat_log = scrolledtext.ScrolledText(root, wrap=tk.WORD, state="disabled", font=("Arial", 11))
chat_log.pack(fill=tk.BOTH, expand=True, padx=12, pady=(12, 8))
chat_log.configure(state="normal")
chat_log.insert(tk.END, "Acme Shop Support: I can help with orders, shipping, returns, billing, and account access. This is a demo - do not enter passwords or card details.\n\n")
chat_log.configure(state="disabled")

input_frame = tk.Frame(root)
input_frame.pack(fill=tk.X, padx=12, pady=(0, 12))
entry = tk.Entry(input_frame, font=("Arial", 11))
entry.insert(0, "Try: Where is my order ORD-1002?")
entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
button = tk.Button(input_frame, text="Send", command=send_message)
button.pack(side=tk.RIGHT)
entry.bind("<Return>", send_message)
entry.focus_set()

root.mainloop()
