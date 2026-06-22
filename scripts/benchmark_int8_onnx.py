import time
import onnxruntime as ort
from transformers import AutoTokenizer

model_path = "../models/distilbert_int8.onnx"

session = ort.InferenceSession(model_path)

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased-finetuned-sst-2-english"
)

sample_text = "This GPU inference optimization project is amazing."

inputs = tokenizer(
    sample_text,
    return_tensors="np",
    truncation=True,
    padding=True
)

onnx_inputs = {
    "input_ids": inputs["input_ids"],
    "attention_mask": inputs["attention_mask"]
}

# Warm-up
for _ in range(10):
    outputs = session.run(None, onnx_inputs)

# Latency
start = time.time()
outputs = session.run(None, onnx_inputs)
end = time.time()

latency = (end - start) * 1000
print(f"Latency: {latency:.2f} ms")

# Throughput
num_runs = 100
start = time.time()

for _ in range(num_runs):
    outputs = session.run(None, onnx_inputs)

end = time.time()

throughput = num_runs / (end - start)
print(f"Throughput: {throughput:.2f} inf/sec")