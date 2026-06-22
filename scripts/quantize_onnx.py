from onnxruntime.quantization import quantize_dynamic, QuantType

input_model = "../models/distilbert.onnx"
output_model = "../models/distilbert_int8.onnx"

quantize_dynamic(
    input_model,
    output_model,
    weight_type=QuantType.QInt8
)

print("INT8 Quantized ONNX model created successfully.")