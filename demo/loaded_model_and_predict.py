import torch

try:
    from tensorflow.keras.utils import pad_sequences # new version
except:
    from tensorflow.keras.preprocessing.sequence import pad_sequences # old version
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def loaded_model():
    PATH_ROOT_DIR = "."
    PATH_XBERT = PATH_ROOT_DIR + "/models/transformers"

    model = AutoModelForSequenceClassification.from_pretrained(PATH_XBERT, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(PATH_XBERT, use_fast=False)

    return model, tokenizer

def predict_bert(text, model, tokenizer, max_length=120):
    input_ids = torch.tensor([tokenizer.encode(text, max_length=max_length)])
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(device)
    input_ids = input_ids.to(device)
    with torch.no_grad():
        out = model(input_ids)
        probabilities = out.logits.softmax(dim=-1).tolist()[0]
        return probabilities
    return None
