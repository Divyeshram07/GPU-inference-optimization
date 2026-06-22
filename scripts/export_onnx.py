import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask
        ).logits


model_name = "distilbert-base-uncased-finetuned-sst-2-english"

print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

wrapped_model = Wrapper(model)
wrapped_model.eval()

sample_text = "This is a test sentence for ONNX export with dynamic sequence length"

sample = tokenizer(
    sample_text,
    return_tensors="pt",
    padding=True,
    truncation=True
)

output_path = "../models/distilbert.onnx"

print("Exporting model...")

torch.onnx.export(
    wrapped_model,
    (sample["input_ids"], sample["attention_mask"]),
    output_path,
    export_params=True,
    opset_version=14,
    do_constant_folding=True,
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"],
    dynamic_axes={
        "input_ids": {0: "batch_size", 1: "seq_len"},
        "attention_mask": {0: "batch_size", 1: "seq_len"},
        "logits": {0: "batch_size"}
    }
)

print("Export complete.")

if os.path.exists(output_path):
    print("Model saved successfully:", output_path)
else:
    print("Export failed.")