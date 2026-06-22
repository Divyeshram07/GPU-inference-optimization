import streamlit as st
import time
import torch
import onnxruntime as ort
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title="GPU Inference Dashboard", layout="wide")

st.title("🚀 GPU Inference Optimization Dashboard")
st.subheader("Compare FP32, FP16, ONNX and INT8 Inference")

device = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------
# PyTorch Model
# ----------------------------
def load_pytorch_model():
    model_name = "distilbert-base-uncased-finetuned-sst-2-english"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    model.to(device)
    model.eval()

    return tokenizer, model


# ----------------------------
# FP16 Model
# ----------------------------
def load_fp16_model():
    model_name = "distilbert-base-uncased-finetuned-sst-2-english"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    model.to(device)
    model.eval()

    if device == "cuda":
        model.half()

    return tokenizer, model


# ----------------------------
# ONNX Model
# ----------------------------
def load_onnx_model():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, "models", "distilbert.onnx")

    print("Loading ONNX model from:", MODEL_PATH)

    tokenizer = AutoTokenizer.from_pretrained(
        "distilbert-base-uncased-finetuned-sst-2-english"
    )

    session = ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

    return tokenizer, session


# ----------------------------
# INT8 ONNX Model
# ----------------------------
def load_int8_model():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, "models", "distilbert_int8.onnx")

    print("Loading INT8 model from:", MODEL_PATH)

    tokenizer = AutoTokenizer.from_pretrained(
        "distilbert-base-uncased-finetuned-sst-2-english"
    )

    session = ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

    return tokenizer, session


# ----------------------------
# UI
# ----------------------------
mode = st.selectbox(
    "Select Optimization Technique",
    ["PyTorch FP32", "FP16", "ONNX", "ONNX INT8"]
)

text = st.text_area(
    "Enter Input Text",
    "This project is amazing and very useful."
)

if st.button("Run Inference"):
    try:

        # ----------------------------
        # PyTorch FP32
        # ----------------------------
        if mode == "PyTorch FP32":
            tokenizer, model = load_pytorch_model()

            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True
            )

            inputs = {k: v.to(device) for k, v in inputs.items()}

            if device == "cuda":
                torch.cuda.synchronize()

            start = time.time()

            with torch.no_grad():
                outputs = model(**inputs)

            if device == "cuda":
                torch.cuda.synchronize()

            latency = (time.time() - start) * 1000
            logits = outputs.logits

        # ----------------------------
        # FP16
        # ----------------------------
        elif mode == "FP16":
            tokenizer, model = load_fp16_model()

            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True
            )

            inputs = {k: v.to(device) for k, v in inputs.items()}

            if device == "cuda":
                torch.cuda.synchronize()

            start = time.time()

            with torch.no_grad():
                outputs = model(**inputs)

            if device == "cuda":
                torch.cuda.synchronize()

            latency = (time.time() - start) * 1000
            logits = outputs.logits

        # ----------------------------
        # ONNX
        # ----------------------------
        elif mode == "ONNX":
            tokenizer, session = load_onnx_model()

            inputs = tokenizer(
                text,
                return_tensors="np",
                truncation=True,
                padding=True
            )

            print("Input shape:", inputs["input_ids"].shape)

            for inp in session.get_inputs():
                print(inp.name, inp.shape)

            onnx_inputs = {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"]
            }

            start = time.time()
            outputs = session.run(None, onnx_inputs)
            latency = (time.time() - start) * 1000

            logits = torch.tensor(outputs[0])

        # ----------------------------
        # ONNX INT8
        # ----------------------------
        else:
            tokenizer, session = load_int8_model()

            inputs = tokenizer(
                text,
                return_tensors="np",
                truncation=True,
                padding=True
            )

            print("Input shape:", inputs["input_ids"].shape)

            for inp in session.get_inputs():
                print(inp.name, inp.shape)

            onnx_inputs = {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"]
            }

            start = time.time()
            outputs = session.run(None, onnx_inputs)
            latency = (time.time() - start) * 1000

            logits = torch.tensor(outputs[0])

        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item() * 100

        sentiment = "Positive 😀" if pred == 1 else "Negative 😞"

        st.success("Inference Completed Successfully")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Prediction", sentiment)

        with col2:
            st.metric("Latency", f"{latency:.2f} ms")

        with col3:
            st.metric("Confidence", f"{confidence:.2f}%")

    except Exception as e:
        st.error(f"Error: {str(e)}")