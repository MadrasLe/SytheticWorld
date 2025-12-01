# -----------------------------------------------------------------------------
# Script de Geração de Dados Sintéticos usando Evol-Instruct
# Baseado no método WizardLM
# -----------------------------------------------------------------------------
# !pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

import torch
from unsloth import FastLanguageModel
from tqdm import tqdm
import random

# --- Configurações ---
MODEL_NAME = "unsloth/llama-3-8b-Instruct-bnb-4bit"
MAX_SEQ_LENGTH = 2048
OUTPUT_FILE = "outputs_evol_instruct.txt"
SEED_PROMPTS_FILE = "prompts_en.txt"

# Templates de Evolução
EVOL_TEMPLATES = [
    # 1. Adicionar Restrições
    "I want you to rewrite the following prompt to make it more complex. Please add one more constraint/requirement to it.\nPrompt: {prompt}\nNew Prompt:",
    # 2. Aprofundamento
    "I want you to rewrite the following prompt to make it more complex. Please require a deeper level of reasoning and explanation.\nPrompt: {prompt}\nNew Prompt:",
    # 3. Concretização
    "I want you to rewrite the following prompt to make it more complex. Please ask for specific, concrete examples or real-world applications.\nPrompt: {prompt}\nNew Prompt:",
    # 4. Aumentar Raciocínio (Step-by-step)
    "I want you to rewrite the following prompt to make it more complex. Please explicitly ask for a step-by-step reasoning process.\nPrompt: {prompt}\nNew Prompt:"
]

def main():
    print(f"--- Iniciando Evol-Instruct Gen ---")
    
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
            seed_prompts = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Arquivo '{SEED_PROMPTS_FILE}' não encontrado. Criando um exemplo.")
        seed_prompts = ["Explain quantum entanglement.", "Write a python function to sort a list.", "Describe the benefits of meditation."]

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out_file:
        
        for i, seed in enumerate(tqdm(seed_prompts, desc="Evolving & Generating")):
            
            # --- FASE 1: EVOLUÇÃO DO PROMPT ---
            evolution_type = random.choice(EVOL_TEMPLATES)
            evol_prompt_input = evolution_type.format(prompt=seed)
            
            messages_evol = [{"role": "user", "content": evol_prompt_input}]
            inputs_evol = tokenizer.apply_chat_template(messages_evol, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
            
            # Gera o Novo Prompt
            outputs_evol = model.generate(input_ids=inputs_evol, max_new_tokens=256, use_cache=True)
            # Extrai apenas o novo prompt (cortando a entrada)
            new_prompt = tokenizer.decode(outputs_evol[0][inputs_evol.shape[1]:], skip_special_tokens=True).strip()
            
            # --- FASE 2: GERAÇÃO DA RESPOSTA PARA O NOVO PROMPT ---
            messages_final = [
                {"role": "system", "content": "You are a helpful and intelligent assistant."},
                {"role": "user", "content": new_prompt}
            ]
            inputs_final = tokenizer.apply_chat_template(messages_final, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
            
            outputs_final = model.generate(input_ids=inputs_final, max_new_tokens=1024, use_cache=True)
            final_response = tokenizer.decode(outputs_final[0][inputs_final.shape[1]:], skip_special_tokens=True).strip()
            
            # Salvar
            out_file.write(f"### Seed {i+1}:\n{seed}\n")
            out_file.write(f"### Evolved Prompt:\n{new_prompt}\n")
            out_file.write(f"### Response:\n{final_response}\n")
            out_file.write(f"{'='*80}\n\n")
            out_file.flush()

    print(f"Concluído! Resultados em '{OUTPUT_FILE}'")

if __name__ == "__main__":
    main()
