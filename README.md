# Gerador de Dados Sintéticos com LLMs (Llama 3 & Unsloth)

Este repositório contém um conjunto de scripts para geração, evolução e rotulagem de dados sintéticos utilizando Large Language Models (LLMs). O projeto implementa técnicas avançadas de *Data Synthesis* para criar datasets de alta qualidade para treinamento e fine-tuning de modelos.

O foco é na eficiência, utilizando a biblioteca `unsloth` e modelos quantizados (4-bit).

## 📋 Funcionalidades e Métodos

O repositório implementa diferentes estratégias de geração de dados:

### 1. Geração Básica
*   **Geração Simples (`generated_simple.py`)**: Gera respostas para uma lista de prompts. Ideal para testes rápidos.
*   **Geração em Lote (`generated_batch.py`)**: Script otimizado para alta performance (Batch Inference), capaz de processar múltiplos prompts simultaneamente. Use este para grandes volumes de dados.

### 2. Evol-Instruct (WizardLM)
*   **Script: `evol_instruct_gen.py`**
*   **Conceito**: Baseado no método do WizardLM. Em vez de responder diretamente a um prompt simples (ex: "Explique Java"), o modelo primeiro *evolui* o prompt para torná-lo mais complexo (ex: "Explique conceitos de Java como polimorfismo usando exemplos práticos de código").
*   **Objetivo**: Criar datasets de instruções complexas para melhorar a capacidade de raciocínio do modelo.

### 3. Self-Refinement (Auto-Refinamento)
*   **Script: `self_refinement_gen.py`**
*   **Conceito**: Implementa um ciclo de qualidade:
    1.  **Draft**: O modelo gera uma primeira versão da resposta.
    2.  **Crítica**: O modelo critica o próprio texto, apontando falhas, erros ou falta de clareza.
    3.  **Refinamento**: O modelo reescreve a resposta baseada na crítica.
*   **Objetivo**: Produzir respostas mais polidas, precisas e livres de alucinações.

### 4. Rotulagem Automática (LLM-as-a-Judge)
*   **Script: `labeled_phi3.py`**
*   **Conceito**: Utiliza o modelo **Phi-3 Mini** (Microsoft) para atuar como um juiz e classificar a qualidade de textos (ex: BOM vs RUIM).
*   **Entrada**: Arquivo CSV (`amostra_para_rotular.csv`) com uma coluna `texto`.
*   **Saída**: Arquivo CSV classificado.

## 🚀 Como Usar

### Pré-requisitos
Este projeto requer um ambiente com suporte a GPU (NVIDIA). Recomendado rodar no Google Colab (T4 GPU) ou localmente com CUDA instalado.

### Instalação

Instale as dependências listadas no `requirements.txt`:

```bash
pip install -r requirements.txt
```

*Nota: O `unsloth` pode exigir passos específicos dependendo da sua versão de CUDA e PyTorch. Consulte o [Github do Unsloth](https://github.com/unslothai/unsloth) se tiver problemas.*

### Preparação
Para os scripts de geração, crie um arquivo chamado `prompts_en.txt` na raiz do projeto com um prompt por linha.

Exemplo de `prompts_en.txt`:
```text
Explain the theory of relativity to a child.
Write a python script to scrape a website.
Describe the history of Rome.
```

### Executando os Scripts

**1. Geração Simples:**
```bash
python generated_simple.py
```
*Saída: `outputs_unsloth.txt`*

**2. Geração Otimizada (Batch):**
```bash
python generated_batch.py
```
*Saída: `outputs_batch.txt`*

**3. Evolução de Instruções (Evol-Instruct):**
```bash
python evol_instruct_gen.py
```
*Saída: `outputs_evol_instruct.txt`*

**4. Auto-Refinamento (Self-Refinement):**
```bash
python self_refinement_gen.py
```
*Saída: `outputs_self_refinement.txt`*

**5. Rotulagem com Phi-3:**
Certifique-se de ter o arquivo `amostra_para_rotular.csv` (separador `;`) com uma coluna `texto`.
```bash
python labeled_phi3.py
```
*Saída: `amostra_rotulada_phi3.csv`*

## 🛠 Estrutura do Projeto

*   `PROPOSTA.md`: Explicação teórica detalhada dos métodos.
*   `evol_instruct_gen.py`: Implementação do Evol-Instruct.
*   `self_refinement_gen.py`: Implementação do Self-Refine.
*   `generated_batch.py`: Inferência rápida em lote.
*   `generated_simple.py`: Inferência simples.
*   `labeled_phi3.py`: Classificação de dados com Phi-3.

## 📄 Créditos

*   **Unsloth AI**: Pela biblioteca de otimização incrível que permite rodar Llama 3 em GPUs modestas.
*   **Meta**: Pelo modelo Llama 3.
*   **Microsoft**: Pelo modelo Phi-3.
