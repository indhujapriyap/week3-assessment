import string
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

# short movie review sentences, label 0 = negative, 1 = positive
data = load_dataset("cornell-movie-review-data/rotten_tomatoes")
data = data["train"]
data = data.shuffle(seed=21)
data = data.select(range(1200))

texts = list(data["text"])
labels = list(data["label"])


def clean(text):
    text = text.lower()
    for p in string.punctuation:
        text = text.replace(p, "")
    return text


cleaned = []
for t in texts:
    c = clean(t)
    cleaned.append(c)

print("Dataset size:", len(cleaned))
print("Negative:", labels.count(0))
print("Positive:", labels.count(1))
print()

print("Tokens of first 3 texts:")
for i in range(3):
    tokens = cleaned[i].split()
    print(tokens)
print()

xtrain, xtest, ytrain, ytest = train_test_split(cleaned, labels, test_size=0.2, random_state=21, stratify=labels)

# save the same split so the baseline and task 4 can use it
train = pd.DataFrame({"text": xtrain, "label": ytrain})
test = pd.DataFrame({"text": xtest, "label": ytest})
train.to_csv("train.csv", index=False)
test.to_csv("test.csv", index=False)
print("Saved train.csv and test.csv")
print("Train size:", len(xtrain))
print("Test size:", len(xtest))