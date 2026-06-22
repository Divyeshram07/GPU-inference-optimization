import os
import onnxruntime as ort

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "distilbert.onnx")

print(MODEL_PATH)

session = ort.InferenceSession(MODEL_PATH)

for inp in session.get_inputs():
    print(inp.name, inp.shape)