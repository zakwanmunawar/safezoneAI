import os
import time
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

FP32_MODEL = "best.onnx"
INT8_MODEL = "best_int8.onnx"

def benchmark_model(model_path: str, runs: int = 50):
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(model_path, providers=providers)
    active_provider = session.get_providers()[0]
    input_name = session.get_inputs()[0].name
    dummy_input = np.random.randn(1, 3, 640, 640).astype(np.float32)

    for _ in range(10):
        session.run(None, {input_name: dummy_input})

    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy_input})
        latencies.append((time.perf_counter() - t0) * 1000)

    avg_ms = float(np.mean(latencies))
    fps = 1000.0 / avg_ms
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    return size_mb, avg_ms, fps, active_provider

if __name__ == "__main__":
    if not os.path.exists(FP32_MODEL):
        raise FileNotFoundError("best.onnx not found in C:\\Projects\\wss-github.")

    print("Running Dynamic INT8 Quantization on best.onnx...")
    quantize_dynamic(
        model_input=FP32_MODEL,
        model_output=INT8_MODEL,
        weight_type=QuantType.QUInt8
    )

    fp32_size, fp32_ms, fp32_fps, prov = benchmark_model(FP32_MODEL)
    int8_size, int8_ms, int8_fps, _ = benchmark_model(INT8_MODEL)

    print(f"\nEdge Benchmark Summary (Provider: {prov})")
    print(f"FP32 ONNX : {fp32_size:.2f} MB | {fp32_ms:.2f} ms/frame | {fp32_fps:.1f} FPS")
    print(f"INT8 ONNX : {int8_size:.2f} MB | {int8_ms:.2f} ms/frame | {int8_fps:.1f} FPS")
    print(f"Size Reduction: {(1 - int8_size / fp32_size) * 100:.1f}%")
