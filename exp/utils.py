# utils.py
import os
import re
import pandas as pd

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_imdb(split, preprocess=True):
    texts, labels = [], []
    base_path = os.path.join("aclImdb", split)

    for label, folder in [(1, "pos"), (0, "neg")]:
        path = os.path.join(base_path, folder)
        for fname in os.listdir(path):
            with open(os.path.join(path, fname), encoding="utf-8") as f:
                text = f.read()
                if preprocess:
                    text = preprocess_text(text)
                texts.append(text)
                labels.append(label)

    return pd.DataFrame({"text": texts, "label": labels})
