import matplotlib.pyplot as plt

techniques = ["Baseline", "FP16", "Batch32", "ONNX", "ONNX INT8"]
latency = [20.57, 16.05, 10.39, 8.00, 4.00]
throughput = [54.02, 57.42, 3079.82, 130.16, 211.36]

memory_labels = ["Baseline", "FP16"]
memory = [264.62, 143.88]

# Latency graph
plt.figure(figsize=(8,5))
plt.bar(techniques, latency)
plt.title("Latency Comparison")
plt.ylabel("Latency (ms)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Throughput graph
plt.figure(figsize=(8,5))
plt.bar(techniques, throughput)
plt.title("Throughput Comparison")
plt.ylabel("Inferences/sec")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Memory graph
plt.figure(figsize=(6,4))
plt.bar(memory_labels, memory)
plt.title("Memory Comparison")
plt.ylabel("Memory (MB)")
plt.tight_layout()
plt.show()