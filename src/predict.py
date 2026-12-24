import sys

from transformers import pipeline

from preprocessing import clean_text

MODEL_ID = "tufanalkhuruj/roman-urdu-sentiment-xlmr"


def load_model():
    return pipeline("text-classification", model=MODEL_ID)


def predict(clf, text):
    result = clf(clean_text(text))[0]
    return result["label"], round(result["score"], 2)


if __name__ == "__main__":
    # usage: python src/predict.py yaar ye drama bohat acha tha
    text = " ".join(sys.argv[1:])
    label, score = predict(load_model(), text)
    print(text, "->", label, score)
