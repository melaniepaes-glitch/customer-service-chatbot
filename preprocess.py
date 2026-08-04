import nltk
import string
import numpy as np

from nltk.stem import WordNetLemmatizer


lemmatizer = WordNetLemmatizer()


def tokenize(sentence):
    """
    Splits sentence into words
    """
    return nltk.word_tokenize(sentence)



def lemmatize_words(words):
    """
    Converts words to base form
    """
    return [
        lemmatizer.lemmatize(word.lower())
        for word in words
        if word not in string.punctuation
    ]



def clean_sentence(sentence):
    """
    Tokenize and lemmatize user input
    """
    words = tokenize(sentence)
    words = lemmatize_words(words)

    return words



def bag_of_words(sentence, words_list):

    sentence_words = clean_sentence(sentence)

    bag = np.zeros(len(words_list), dtype=np.float32)

    for word in sentence_words:

        for index, item in enumerate(words_list):

            if item == word:
                bag[index] = 1

    return bag