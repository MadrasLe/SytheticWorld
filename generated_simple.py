# -----------------------------------------------------------------------------
# CÉLULA DE INSTALAÇÃO (Se estiver no Colab, rode isso antes)
# -----------------------------------------------------------------------------
# !pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
# -----------------------------------------------------------------------------

import torch
from unsloth import FastLanguageModel
from tqdm import tqdm  # Para uma barra de progresso elegante

# --- Configurações Iniciais ---
MODEL_NAME = "unsloth/llama-3-8b-Instruct-bnb-4bit" # Modelo 4-bit otimizado
MAX_SEQ_LENGTH = 2048  # Tamanho do contexto
DTYPE = None  # None = auto detection (Float16 para T4, Bfloat16 para Ampere)
LOAD_IN_4BIT = True  # Força a quantização 4-bit do Unsloth

def main():
    print(f"--- Iniciando a Berta-Gen com Unsloth ---")
    print(f"Carregando modelo: {MODEL_NAME}...")

    # 1. Carregamento do Modelo e Tokenizer (Super Rápido com Unsloth)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = MODEL_NAME,
        max_seq_length = MAX_SEQ_LENGTH,
        dtype = DTYPE,
        load_in_4bit = LOAD_IN_4BIT,
        # device_map="auto", # Unsloth gerencia isso nativamente melhor em uma GPU única
    )

    # Otimiza o modelo para inferência (2x mais rápido que HF padrão)
    FastLanguageModel.for_inference(model)

    print("Modelo carregado com sucesso! Preparando para gerar dados...\n")

    # 2. Leitura dos Prompts
    try:
        with open("prompts_en.txt", "r", encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print("Ah, querido! Não encontrei o arquivo 'prompts_en.txt'. Crie-o primeiro.")
        return

    # 3. Loop de Geração
    # Abrimos o arquivo em modo 'append' ou 'write'
    with open("outputs_unsloth.txt", "w", encoding="utf-8") as out_file:
        
        # Usamos tqdm para você acompanhar o progresso visualmente
        for i, user_prompt in enumerate(tqdm(prompts, desc="Gerando"), start=1):
            
            # APLICAÇÃO DO TEMPLATE DO LLAMA 3
            # É crucial usar o formato correto (<|begin_of_text|><|start_header_id|>...)
            # O tokenizer.apply_chat_template faz isso automaticamente.
            messages = [
                {"role": "system", "content": "You are a helpful assistant."}, # Ou sua persona desejada
                {"role": "user", "content": user_prompt},
            ]
            
            inputs = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True, # Adiciona o token de início da resposta do bot
                return_tensors="pt",
            ).to("cuda")

            # Geração
            outputs = model.generate(
                input_ids=inputs,
                max_new_tokens=1024,     # Limite de tokens para a resposta
                use_cache=True,          # Acelera a geração
                temperature=0.7,         # Criatividade (ajuste conforme gosto)
                top_p=0.9,
                do_sample=True,          # Necessário para temperature funcionar
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )

            # Decodificação (Removemos o prompt original da saída para ficar limpo)
            decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Um pequeno truque para pegar apenas a resposta do assistente, 
            # caso o decode traga o prompt junto (depende da versão do tokenizer):
            # O Llama 3 instruct geralmente separa bem, mas vamos garantir limpando o system prompt se aparecer.
            # Na prática, o tokenizer.decode do output completo trará o prompt. 
            # O jeito mais limpo é fatiar os tokens de saída:
            response_tokens = outputs[0][inputs.shape[1]:]
            resposta_final = tokenizer.decode(response_tokens, skip_special_tokens=True)

            # Escreve no arquivo
            out_file.write(f"### Prompt {i}:\n{user_prompt}\n\nResposta:\n{resposta_final}\n\n{'-'*60}\n\n")
            
            # Força a escrita no disco a cada iteração (bom se o script cair no meio)
            out_file.flush()

    print(f"\n[Sucesso] Processo finalizado, Gabriel! Verifique o arquivo 'outputs_unsloth.txt'.")

if __name__ == "__main__":
    main()