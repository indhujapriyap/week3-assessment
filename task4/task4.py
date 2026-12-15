import time
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification
from transformers import TrainingArguments
from transformers import Trainer
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

examples = ["My order came two days late",
            "The headphones sound really good for the price"]

for s in examples:
    tokens = tokenizer.tokenize(s)
    result = tokenizer(s)
    print("Sentence:", s)
    print("Tokens:", tokens)
    print("Input IDs:", result["input_ids"])
    print("Attention Mask:", result["attention_mask"])
    print()

sentiment = pipeline("sentiment-analysis", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")

reviews = ["The food was fresh and tasty",
           "I waited one hour and nobody answered my call",
           "The shoes are comfortable but the colour faded quickly"]

for r in reviews:
    answer = sentiment(r)
    print("Text:", r)
    print("Label:", answer[0]["label"], "| Score:", round(answer[0]["score"], 4))
print()

ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")

sentences = ["Meena bought a laptop from Flipkart in Coimbatore",
             "Karthik joined Zoho as a developer in Chennai",
             "Anitha travelled from Madurai to Delhi with Air India"]

for s in sentences:
    entities = ner(s)
    print("Sentence:", s)
    for e in entities:
        print(e["word"], "->", e["entity_group"], "| Score:", round(e["score"], 4))
    print()

# same train and test split that task 3 saved
data = load_dataset("csv", data_files={"train": "train.csv", "test": "test.csv"})
train = data["train"]
test = data["test"]


def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=64)


train = train.map(tokenize, batched=True)
test = test.map(tokenize, batched=True)

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2,
    id2label={0: "negative", 1: "positive"},
    label2id={"negative": 0, "positive": 1}
)


def metrics(pred):
    logits = pred.predictions
    labels = pred.label_ids
    preds = logits.argmax(axis=1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "f1": f1}


args = TrainingArguments(
    output_dir="results",
    learning_rate=2e-5,
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    eval_strategy="epoch",
    logging_strategy="epoch",
    save_strategy="no",
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train,
    eval_dataset=test,
    compute_metrics=metrics
)

start = time.time()
trainer.train()
end = time.time()
berttraintime = end - start

start = time.time()
result = trainer.evaluate()
end = time.time()
bertinfertime = end - start

bertacc = result["eval_accuracy"]
bertf1 = result["eval_f1"]

model.save_pretrained("sentimentmodel")
tokenizer.save_pretrained("sentimentmodel")
print("Model saved in sentimentmodel folder")
print()

# TF-IDF baseline on the same split, timed the same way
traindf = pd.read_csv("train.csv")
testdf = pd.read_csv("test.csv")

start = time.time()
vectorizer = TfidfVectorizer()
trainvectors = vectorizer.fit_transform(traindf["text"])
baseline = LogisticRegression(max_iter=1000)
baseline.fit(trainvectors, traindf["label"])
end = time.time()
tfidftraintime = end - start

start = time.time()
testvectors = vectorizer.transform(testdf["text"])
basepreds = baseline.predict(testvectors)
end = time.time()
tfidfinfertime = end - start

tfidfacc = accuracy_score(testdf["label"], basepreds)
tfidff1 = f1_score(testdf["label"], basepreds, average="macro")

print("Comparison table")
print("Model          | Accuracy | Macro F1 | Train time (s) | Inference time (s)")
print("TF-IDF + LR    |", round(tfidfacc, 4), "|", round(tfidff1, 4), "|", round(tfidftraintime, 2), "|", round(tfidfinfertime, 4))
print("DistilBERT     |", round(bertacc, 4), "|", round(bertf1, 4), "|", round(berttraintime, 2), "|", round(bertinfertime, 4))