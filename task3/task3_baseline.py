import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

xtrain = list(train["text"])
ytrain = list(train["label"])
xtest = list(test["text"])
ytest = list(test["label"])

vectorizer = TfidfVectorizer()
trainvectors = vectorizer.fit_transform(xtrain)
testvectors = vectorizer.transform(xtest)

model = LogisticRegression(max_iter=1000)
model.fit(trainvectors, ytrain)

preds = model.predict(testvectors)
acc = accuracy_score(ytest, preds)
f1 = f1_score(ytest, preds, average="macro")
matrix = confusion_matrix(ytest, preds)

print("TF-IDF baseline accuracy:", round(acc, 4))
print("TF-IDF baseline macro F1:", round(f1, 4))
print("Confusion matrix (rows = actual, columns = predicted):")
print(matrix)
print()

words = vectorizer.get_feature_names_out()
weights = model.coef_[0]

pairs = []
for i in range(len(words)):
    pairs.append([weights[i], words[i]])

pairs.sort()

# most negative weights point to class 0, most positive weights to class 1
print("Top 10 words for negative:")
for i in range(10):
    print(pairs[i][1])
print()

print("Top 10 words for positive:")
for i in range(1, 11):
    print(pairs[-i][1])