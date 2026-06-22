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

batch_sizes = [1, 8, 16, 32]

sample_text = "This GPU inference optimization project is very exciting."

for batch_size in batch_sizes:
    print(f"\nTesting Batch Size: {batch_size}")

    texts = [sample_text] * batch_size

    inputs = tokenizer(
        texts,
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

    num_runs = 100
    start = time.time()

    with torch.no_grad():
        for _ in range(num_runs):
            outputs = model(**inputs)

    torch.cuda.synchronize()
    end = time.time()

    total_time = end - start
    throughput = (num_runs * batch_size) / total_time
    latency = (total_time / num_runs) * 1000

    memory = torch.cuda.memory_allocated() / (1024 ** 2)

    print(f"Latency: {latency:.2f} ms")
    print(f"Throughput: {throughput:.2f} inf/sec")
    print(f"Memory: {memory:.2f} MB")