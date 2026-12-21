"""
Fine-tune DistilBERT for binary sentiment classification.
Run this script in Google Colab or another Python environment with enough memory.
Dataset: load_dataset("rotten_tomatoes") from Hugging Face Datasets.
Labels: 0 = negative, 1 = positive.
"""
import json
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, TrainingArguments, Trainer
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "./sentiment_model"
MAX_LENGTH = 256

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

def main():
    print("Loading Rotten Tomatoes dataset...")
    dataset = load_dataset("rotten_tomatoes")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_batch(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    tokenized = dataset.map(tokenize_batch, batched=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2,
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1}
    )

    training_args = TrainingArguments(
        output_dir="./training_checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=2,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Starting fine-tuning...")
    trainer.train()

    print("Evaluating on the held-out test set...")
    test_results = trainer.evaluate(tokenized["test"])
    print(test_results)

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    with open(f"{OUTPUT_DIR}/labels.json", "w", encoding="utf-8") as f:
        json.dump({"0": "Negative", "1": "Positive"}, f, indent=2)
    with open(f"{OUTPUT_DIR}/test_metrics.json", "w", encoding="utf-8") as f:
        json.dump({k: float(v) for k, v in test_results.items()}, f, indent=2)

    print(f"Done. Fine-tuned model saved in: {OUTPUT_DIR}")
    print("Copy the sentiment_model folder into the Streamlit app folder to run the app.")

if __name__ == "__main__":
    main()
