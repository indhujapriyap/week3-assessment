import numpy as np
import pandas as pd
import gensim.downloader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

glove = gensim.downloader.load("glove-wiki-gigaword-50")

print("5 nearest words to food:")
near = glove.most_similar("food", topn=5)
for pair in near:
    print(pair[0], ":", round(pair[1], 4))
print()

print("5 nearest words to phone:")
near = glove.most_similar("phone", topn=5)
for pair in near:
    print(pair[0], ":", round(pair[1], 4))
print()

result = glove.most_similar(positive=["king", "woman"], negative=["man"], topn=1)
print("king - man + woman ->", result[0][0])
print()

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

xtrain = list(train["text"])
ytrain = list(train["label"])
xtest = list(test["text"])
ytest = list(test["label"])


def makevector(sentence):
    words = sentence.split()
    vectors = []
    for w in words:
        if w in glove:
            vectors.append(glove[w])
    # if no word is known, use a vector of zeros
    if len(vectors) == 0:
        return np.zeros(50)
    average = np.mean(vectors, axis=0)
    return average


trainvectors = []
for s in xtrain:
    v = makevector(s)
    trainvectors.append(v)

testvectors = []
for s in xtest:
    v = makevector(s)
    testvectors.append(v)

glovemodel = LogisticRegression(max_iter=1000)
glovemodel.fit(trainvectors, ytrain)
glovepreds = glovemodel.predict(testvectors)
gloveacc = accuracy_score(ytest, glovepreds)

vectorizer = TfidfVectorizer()
tfidftrain = vectorizer.fit_transform(xtrain)
tfidftest = vectorizer.transform(xtest)

tfidfmodel = LogisticRegression(max_iter=1000)
tfidfmodel.fit(tfidftrain, ytrain)
tfidfpreds = tfidfmodel.predict(tfidftest)
tfidfacc = accuracy_score(ytest, tfidfpreds)

print("Sentence vector (GloVe average) accuracy:", round(gloveacc, 4))
print("TF-IDF accuracy:", round(tfidfacc, 4))