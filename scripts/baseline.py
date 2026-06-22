import time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Device setup
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using Device:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# Model
model_name = "distilbert-base-uncased-finetuned-sst-2-english"

print("\nLoading model...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

model.to(device)
model.eval()

print("Model loaded successfully.")

# Sample text
sample_text = "This GPU inference optimization project is very exciting."

inputs = tokenizer(
    sample_text,
    return_tensors="pt",
    truncation=True,
    padding=True
)

inputs = {k: v.to(device) for k, v in inputs.items()}

# Warm-up runs
print("\nWarming up GPU...")
for _ in range(10):
    with torch.no_grad():
        _ = model(**inputs)

if device == "cuda":
    torch.cuda.synchronize()

print("Warm-up complete.")

# Single inference latency
print("\nRunning latency benchmark...")

start = time.time()

with torch.no_grad():
    outputs = model(**inputs)

if device == "cuda":
    torch.cuda.synchronize()

end = time.time()

latency = (end - start) * 1000
print(f"Latency: {latency:.2f} ms")

# Throughput benchmark
print("\nRunning throughput benchmark...")

num_runs = 100

if device == "cuda":
    torch.cuda.synchronize()

start = time.time()

with torch.no_grad():
    for _ in range(num_runs):
        outputs = model(**inputs)

if device == "cuda":
    torch.cuda.synchronize()

end = time.time()

total_time = end - start
throughput = num_runs / total_time

print(f"Throughput: {throughput:.2f} inferences/sec")

# Memory usage
if device == "cuda":
    memory = torch.cuda.memory_allocated() / (1024 ** 2)
    print(f"GPU Memory Used: {memory:.2f} MB")