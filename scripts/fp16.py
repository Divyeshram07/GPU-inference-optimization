import time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using Device:", device)

model_name = "distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

model.to(device)
model.eval()

# Convert model to FP16
model.half()

sample_text = "This GPU inference optimization project is very exciting."

inputs = tokenizer(
    sample_text,
    return_tensors="pt",
    truncation=True,
    padding=True
)

inputs = {k: v.to(device) for k, v in inputs.items()}

# Warm-up
for _ in range(10):
    with torch.no_grad():
        _ = model(**inputs)

torch.cuda.synchronize()

# Latency benchmark
start = time.time()

with torch.no_grad():
    outputs = model(**inputs)

torch.cuda.synchronize()
end = time.time()

latency = (end - start) * 1000
print(f"Latency: {latency:.2f} ms")

# Throughput benchmark
num_runs = 100

torch.cuda.synchronize()
start = time.time()

with torch.no_grad():
    for _ in range(num_runs):
        outputs = model(**inputs)

torch.cuda.synchronize()
end = time.time()

throughput = num_runs / (end - start)
print(f"Throughput: {throughput:.2f} inf/sec")

memory = torch.cuda.memory_allocated() / (1024 ** 2)
print(f"GPU Memory Used: {memory:.2f} MB")