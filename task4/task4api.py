from fastapi import FastAPI
from pydantic import BaseModel
from pydantic import Field
from transformers import pipeline

app = FastAPI()

# load the saved model only once, when the server starts
classifier = pipeline("text-classification", model="sentimentmodel", tokenizer="sentimentmodel")


class Feedback(BaseModel):
    # min_length=1 makes empty text return 422
    text: str = Field(min_length=1)


@app.post("/predict")
def predict(item: Feedback):
    result = classifier(item.text)
    label = result[0]["label"]
    score = result[0]["score"]
    return {"label": label, "confidence": score}