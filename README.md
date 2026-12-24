# Roman Urdu Sentiment Analysis: Classical ML vs Multilingual Transformers

Fine-tuned XLM-RoBERTa to classify noisy Roman Urdu text as positive or negative (test macro F1 0.825), compared against TF-IDF baselines, mBERT and MuRIL, and published on the Hugging Face Hub.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TufanAnalyst/roman-urdu-sentiment-analysis/blob/main/notebooks/Roman_Urdu_Sentiment_Analysis.ipynb)
[![Model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-model-yellow)](https://huggingface.co/tufanalkhuruj/roman-urdu-sentiment-xlmr)

---

## Overview

Roman Urdu is Urdu written in the Latin alphabet. Millions of people use it online and in messaging, but it has no standard spelling and very few NLP resources. This project builds an end-to-end sentiment pipeline for it:

- data cleaning and exploratory analysis,
- a text normalization step for noisy social media text,
- TF-IDF baselines (Logistic Regression, Linear SVM) with hyperparameter tuning,
- fine-tuning of three multilingual transformers (XLM-RoBERTa, mBERT, MuRIL) with the same data and settings,
- an honest final evaluation on a held-out test set that was used once,
- error analysis of the best model,
- publishing the model on the Hugging Face Hub so anyone can load it with the `transformers` pipeline.

## Problem Statement

Build a sentiment classifier for informal Roman Urdu text and understand where and why it fails.

Why it is hard:
- **Inconsistent spelling:** "acha", "achha" and "accha" all mean the same thing.
- **Code-mixing:** English, Urdu and Roman Urdu often appear in one sentence.
- **Negation, sarcasm and slang:** the meaning often depends on context, not on single words.
- **Low-resource setting:** limited labeled data and few pretrained models.

## Dataset

**Roman Urdu Sentiment Analysis Dataset (RUSAD)** from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/854/roman+urdu+sentiment+analysis+dataset+(rusad)), created by Khawar Mehmood, Daryl Essam and Muhammad Kamran Malik.

| | |
|---|---|
| Raw size | 11,000 texts with binary labels (pos / neg) |
| After cleaning | 10,997 texts (2 duplicates and 1 row with a blank label removed) |
| Class balance | 5,699 positive (about 52%) and 5,298 negative (about 48%) |
| Split | 7,697 train / 1,650 validation / 1,650 test (stratified, seed 42) |
| License | CC BY 4.0 |

The texts are informal, with @mentions, emojis, slang and inconsistent spelling. They cover mixed topics (drama comments, political comments, and some phone reviews).

The data file is included in `data/` unmodified, with credit to the authors (see `data/README.md`).

Citation:
```
Mehmood, K., Essam, D., & Malik, M. (2018). Roman Urdu Sentiment Analysis Dataset (RUSAD) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C59046
```

## Tools and Technologies

- **Language:** Python
- **Data and analysis:** pandas, NumPy, matplotlib, seaborn, WordCloud
- **Classical ML:** scikit-learn (TF-IDF, Logistic Regression, LinearSVC, RandomizedSearchCV)
- **Deep learning:** PyTorch, Hugging Face Transformers and Datasets
- **Models:** XLM-RoBERTa base, multilingual BERT, MuRIL
- **Publishing:** Hugging Face Hub
- **Environment:** Google Colab (T4 GPU)

## Methods

1. **Data cleaning:** removed duplicates and one row with a blank label, fixed the column order, encoded labels (pos = 1, neg = 0).
2. **EDA:** class balance, text length, common words, word clouds, and checks for censored words.
3. **Text normalization (`clean_text`):** lowercase, remove links, remove @mentions and #hashtags (including the "@ name" form written with a space), shrink letters repeated three or more times ("kaptaaaaan" becomes "kaptan"). Emojis, punctuation and digits are kept on purpose because they can carry sentiment.
4. **Split:** stratified 70 / 15 / 15 into train, validation and test. The validation set is used to compare models and pick the best epoch. The test set is used once at the end.
5. **Baselines:** TF-IDF (word 1 to 2-grams, `min_df=2`) with Logistic Regression and Linear SVM.
6. **Tuning:** randomized search (15 candidates, 5-fold cross-validation on the training set) over n-gram range, `min_df` and `C`.
7. **Transformer fine-tuning:** XLM-RoBERTa, mBERT and MuRIL, each with the same settings: up to 4 epochs, learning rate 2e-5, batch size 16, max length 128, mixed precision, early stopping (patience 2) and the best checkpoint chosen by validation macro F1.
8. **Final evaluation:** the best model (XLM-R) scored once on the held-out test set.
9. **Error analysis:** manual review of a sample of the model's wrong test predictions.
10. **Publishing:** saved the model and pushed it to the Hugging Face Hub, then reloaded it from the Hub to confirm it works.

## Key Insights

- **A fine-tuned transformer beat the baselines.** XLM-R reached 0.845 macro F1 on validation, about 2 points above the TF-IDF models (0.822 and 0.823).
- **Hyperparameter tuning did not help the baselines.** It changed validation F1 by less than 0.001, so the limit was the features, not the settings.
- **A model built for Indian languages did not help.** MuRIL scored lowest (0.808), below the TF-IDF baselines. Roman Urdu seems to be a different problem from the languages and scripts it was trained on.
- **mBERT (0.827) was close to the baselines.**
- **Validation scores are slightly optimistic.** XLM-R dropped from 0.845 on validation to 0.825 on the test set, because validation was used to pick the epoch and the model. The test score is the number to trust.
- **Censored or disguised words were not a problem in this dataset.** No word had a symbol inside it (like b@d). The 134 texts with symbols were mostly @mentions written with a space, and the letter-digit matches were mostly phone model names (s4, 6gb).
- **The data is mixed.** About 6% of the texts mention phones (rough keyword match), the rest are general comments.

## Model and Output

**Published model:** [tufanalkhuruj/roman-urdu-sentiment-xlmr](https://huggingface.co/tufanalkhuruj/roman-urdu-sentiment-xlmr)

Load it with the `transformers` pipeline. Clean the text first, the same way as in training:

```python
import re
from transformers import pipeline

def clean_text(t):
    t = t.lower()
    t = re.sub(r"http\S+", " ", t)
    t = re.sub(r"[@#]\s*\w+(?:\s*_\s*\w+)*", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

clf = pipeline("text-classification", model="tufanalkhuruj/roman-urdu-sentiment-xlmr")
clf(clean_text("yaar ye drama bohat acha tha"))
```

Example predictions from the published model (from the notebook):

| Text | Prediction | Score |
|---|---|---|
| yaar ye drama bohat acha tha | positive | 1.00 |
| bilkul bekar phone hai, paise zaya | negative | 0.98 |
| kya kamal ka kaam kiya hai aap ne | positive | 0.99 |
| ye mujhe pasand nahi aaya | negative | 0.96 |

## Results

All scores are macro F1. Validation scores were used to compare models. The test score is the final result.

| Model | Split | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression | validation | 0.822 |
| TF-IDF + Linear SVM | validation | 0.823 |
| MuRIL | validation | 0.808 |
| mBERT | validation | 0.827 |
| XLM-RoBERTa | validation | 0.845 |
| **XLM-RoBERTa (final)** | **test** | **0.825** |

![Model comparison](results/model_comparison.png)

**Final test performance (XLM-R, 1,650 texts):** accuracy 0.825, macro F1 0.825. The model got 288 texts wrong (17.5%).

| Class | Precision | Recall | F1 |
|---|---|---|---|
| negative | 0.80 | 0.85 | 0.83 |
| positive | 0.85 | 0.80 | 0.83 |

### Confusion Matrix (test set)
![Confusion Matrix](results/confusion_matrix.png)

### Error Analysis

Reading a sample of 20 wrong test predictions, the mistakes fall into a few groups:

- **Negation:** words like "nahi" push the model toward negative even when the meaning is positive.
- **Mixed sentiment:** negative words inside an overall positive message.
- **Sarcasm and idioms:** phrases like "zakhmon par lemon" (salt on wounds) look positive on the surface but are criticism.
- **Spelling variation:** some positive texts with unusual spellings were misread.
- **Doubtful labels:** a few texts have no clear sentiment or look mislabeled, so some errors may be label noise.

Errors cluster around negation, sarcasm and mixed sentiment, where the meaning depends on context rather than single words.

### Limitations

- Binary labels only (no neutral class).
- Evaluated only on a held-out split of the same dataset, not on independently collected comments, so real-world performance may be lower.
- Each model was trained once with one seed, so gaps of about one point between models are within normal run-to-run noise.
- The error analysis is based on a sample of 20 wrong predictions, not all 288.
- The dataset mixes topics, and scores may differ by domain.

## Demo App

I built a Streamlit app to demo this project and deployed it on Streamlit Community Cloud. The model is hosted on Hugging Face, and the app loads it from there. Type a Roman Urdu sentence and it shows whether it is positive or negative, with a confidence score.

**Try it live:** [Open the app](https://roman-urdu-sentiment-zzz.streamlit.app/)

![App demo](results/demo.gif)

## How to Run

**Option 1: use the published model (no training).**

```bash
git clone https://github.com/TufanAnalyst/roman-urdu-sentiment-analysis.git
cd roman-urdu-sentiment-analysis
pip install -r requirements.txt
python src/predict.py yaar ye drama bohat acha tha
```

The first run downloads the model (about 1.1 GB) from the Hugging Face Hub.

**To run the demo app on your computer**, from the project folder:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

**Option 2: rerun the notebook in Google Colab.**

1. Click the **Open in Colab** badge above and switch the runtime to a **T4 GPU** (Runtime, Change runtime type).
2. When Step 1 asks for a file, upload `data/Dataset 11000 Reviews.tsv`.
3. Run the cells in order. Note that the MuRIL and mBERT training cells retrain those models (about 15 minutes each). You can skip them, because the comparison table in Step 12 has their scores typed in.
4. Step 15 pushes the model to Hugging Face and needs your own account and token. Change the repo name in `push_to_hub` to your own, or skip that step.

## Repository Structure

```
roman-urdu-sentiment-analysis/
├── README.md
├── requirements.txt
├── .streamlit/
│   └── config.toml          # app colors
├── app/
│   ├── streamlit_app.py     # demo app
│   └── requirements.txt
├── notebooks/
│   └── Roman_Urdu_Sentiment_Analysis.ipynb
├── src/
│   ├── preprocessing.py     # clean_text
│   ├── modeling.py          # fine-tuning and evaluation helpers
│   └── predict.py           # load the published model and predict
├── data/
│   ├── Dataset 11000 Reviews.tsv
│   └── README.md
└── results/
    ├── model_comparison.png
    ├── confusion_matrix.png
    └── demo.gif
    
```
## Author and Contact

**Ahmad Munir**

- Email: ahmad.munir.data@gmail.com
- LinkedIn: [ahmad-munir-437430376](https://www.linkedin.com/in/ahmad-munir-437430376)
- GitHub: [TufanAnalyst](https://github.com/TufanAnalyst)
- Hugging Face: [tufanalkhuruj](https://huggingface.co/tufanalkhuruj)
