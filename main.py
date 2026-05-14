from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoTokenizer
import os

model_path = "./model/original"  # Pasta onde estão seus arquivos (config.json, safetensors, etc)
output_dir = "./model/onnx"
quantized_dir = "./model/onnx_q8"

print("--- Passo 1: Exportando Safetensors para ONNX (FP32) ---")
# O Optimum detecta automaticamente o model.safetensors e o config.json
model = ORTModelForSequenceClassification.from_pretrained(model_path, export=True)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Salva o modelo base em ONNX
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print(f"Modelo original ONNX salvo em: {output_dir}")

print("\n--- Passo 2: Iniciando Quantização INT8 ---")
# Criamos o quantizador a partir do modelo ONNX que acabamos de gerar
quantizer = ORTQuantizer.from_pretrained(output_dir)

# Configuramos a quantização dinâmica (melhor para modelos de texto/NLP)
# A configuração 'avx512_vnni' é otimizada para CPUs modernas, mas funciona em todas
qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)

# Aplica a quantização (Isso é rápido!)
quantizer.quantize(
    save_dir=quantized_dir,
    quantization_config=qconfig,
)

print(f"\nSucesso! Modelo quantizado disponível em: {quantized_dir}")