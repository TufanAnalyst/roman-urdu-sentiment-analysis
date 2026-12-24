import matplotlib.pyplot as plt
from datasets import Dataset
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             ConfusionMatrixDisplay)
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, TrainingArguments, Trainer,
                          EarlyStoppingCallback)

MAX_LENGTH = 128


def make_ds(tok, X, y):
    ds = Dataset.from_dict({"text": X.tolist(), "label": [int(v) for v in y]})
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LENGTH), batched=True)


def compute_metrics(p):
    preds = p.predictions.argmax(axis=1)
    return {"f1": f1_score(p.label_ids, preds, average="macro"),
            "accuracy": accuracy_score(p.label_ids, preds)}


def train_model(model_name, out_dir, X_train, y_train, X_val, y_val, seed=42):
    tok = AutoTokenizer.from_pretrained(model_name)

    train_ds = make_ds(tok, X_train, y_train)
    val_ds = make_ds(tok, X_val, y_val)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    args = TrainingArguments(
        output_dir=out_dir, num_train_epochs=4, learning_rate=2e-5,
        per_device_train_batch_size=16, per_device_eval_batch_size=32,
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1",
        fp16=True, seed=seed, report_to="none",   # fp16 needs a GPU
    )

    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tok,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    return trainer, tok, val_ds


def evaluate(trainer, val_ds, y_val, name):
    pred = trainer.predict(val_ds).predictions.argmax(axis=1)
    print(name, "F1:", f1_score(y_val, pred, average="macro"))
    print(classification_report(y_val, pred, target_names=["neg", "pos"]))
    ConfusionMatrixDisplay.from_predictions(y_val, pred, display_labels=["neg", "pos"])
    plt.title(name)
    plt.show()
    return pred
