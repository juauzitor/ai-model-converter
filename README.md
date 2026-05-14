# AI Model Converter

Conversor de modelos de IA para formato ONNX com suporte a quantização INT8.

## Sobre

Este projeto converte modelos de classificação de sequência em formato **Safetensors** (Hugging Face) para o formato **ONNX**, gerando duas versões:

- **ONNX FP32**: Modelo completo com precisão em ponto flutuante 32 bits
- **ONNX INT8**: Modelo quantizado em inteiros 8 bits (redução de tamanho e consumo de memória)

## Estrutura de Modelos

```
models/
├── original/        # Entrada: modelo em Safetensors
├── onnx/           # Saída: modelo ONNX FP32 + tokenizer
└── onnx_q8/        # Saída: modelo ONNX quantizado INT8 + tokenizer
```

## Uso

1. Colocar o modelo original em `models/original/` (deve conter: `config.json`, `model.safetensors`, `tokenizer.json`)

2. Instalar dependências:
```bash
pip install -r requirements.txt
```

3. Executar a conversão:
```bash
python main.py
```

Os modelos convertidos estarão disponíveis em `models/onnx/` e `models/onnx_q8/`.

## Dependências

- `optimum` - Ferramentas de otimização de modelos
- `onnxruntime` - Runtime para executar modelos ONNX
- `transformers` - Biblioteca Hugging Face para NLP
