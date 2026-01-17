from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import load_dataset

MODEL_NAME = "bert-base-uncased"
NUM_LABELS = 2

def main():
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS
    )

    dataset = load_dataset("imdb")

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=128
        )

    dataset = dataset.map(tokenize, batched=True)
    dataset.set_format(
        "torch",
        columns=["input_ids", "attention_mask", "label"]
    )

    training_args = TrainingArguments(
        output_dir="results",
        evaluation_strategy="epoch",
        per_device_train_batch_size=8,
        num_train_epochs=2,
        logging_dir="logs",
        save_strategy="epoch",
        load_best_model_at_end=True
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"]
    )

    trainer.train()

if __name__ == "__main__":
    main()
