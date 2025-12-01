# -----------------------------------------------------------------------------
# Script de Geração de Dados Sintéticos usando Self-Refinement
# Gera -> Critica -> Refina
# -----------------------------------------------------------------------------
# !pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

import torch
from unsloth import FastLanguageModel
from tqdm import tqdm

# --- Configurações ---
MODEL_NAME = "unsloth/llama-3-8b-Instruct-bnb-4bit"
MAX_SEQ_LENGTH = 2048
OUTPUT_FILE = "outputs_self_refinement.txt"
SEED_PROMPTS_FILE = "prompts_en.txt"

def generate_text(model, tokenizer, messages, max_tokens=1024):
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
    outputs = model.generate(input_ids=inputs, max_new_tokens=max_tokens, use_cache=True)
    return tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True).strip()

def main():
    print(f"--- Iniciando Self-Refinement Gen ---")
    
    # 1. Carregar Modelo
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = MODEL_NAME,
        max_seq_length = MAX_SEQ_LENGTH,
        dtype = None,
        load_in_4bit = True,
    )
    FastLanguageModel.for_inference(model)
    
    # 2. Carregar Seeds
    try:
        with open(SEED_PROMPTS_FILE, "r", encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Arquivo '{SEED_PROMPTS_FILE}' não encontrado. Criando um exemplo.")
        prompts = ["Write a short story about a robot who loves gardening."]

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out_file:
        
        for i, prompt in enumerate(tqdm(prompts, desc="Refining")):
            
            # --- PASSO 1: DRAFT INICIAL ---
            messages = [{"role": "user", "content": prompt}]
            draft = generate_text(model, tokenizer, messages)
            
            # --- PASSO 2: CRÍTICA ---
            critique_prompt = f"Critique the following text based on the prompt '{prompt}'. Identify any logical errors, lack of detail, or stylistic issues.\nText:\n{draft}\nCritique:"
            messages_critique = [{"role": "user", "content": critique_prompt}]
            critique = generate_text(model, tokenizer, messages_critique, max_tokens=512)
            
            # --- PASSO 3: REFINAMENTO ---
            refine_prompt = f"Rewrite the following text based on the critique to improve it.\nOriginal Text:\n{draft}\nCritique:\n{critique}\nRefined Text:"
            messages_refine = [{"role": "user", "content": refine_prompt}]
            final_version = generate_text(model, tokenizer, messages_refine)
            
            # Salvar tudo (para dataset de preferências DPO ou apenas pelo resultado final)
            out_file.write(f"### Prompt {i+1}:\n{prompt}\n")
            out_file.write(f"--- Draft ---\n{draft}\n")
            out_file.write(f"--- Critique ---\n{critique}\n")
            out_file.write(f"--- Final Version ---\n{final_version}\n")
            out_file.write(f"{'='*80}\n\n")
            out_file.flush()

    print(f"Concluído! Resultados em '{OUTPUT_FILE}'")

if __name__ == "__main__":
    main()
