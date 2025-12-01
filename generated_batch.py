# -----------------------------------------------------------------------------
# 1. INSTALAÇÃO OTIMIZADA (Rode isso primeiro)
# -----------------------------------------------------------------------------
# !pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"


import torch
from unsloth import FastLanguageModel
from tqdm import tqdm

# --- Configurações Críticas ---
MODEL_NAME = "unsloth/llama-3-8b-Instruct-bnb-4bit"
BATCH_SIZE = 16  # T4 aguenta entre 4 a 8 prompts simultâneos com contexto médio. Comece com 4.
MAX_SEQ_LENGTH = 2048

def chunks(lista, n):
    """Divide a lista em pedaços de tamanho n (lotes)"""
    for i in range(0, len(lista), n):
        yield lista[i : i + n]

def main():
    print(f"--- Berta-Gen: Modo Blindado (Unsloth Batch) ---")
    
    # 1. Carregar Modelo (Sem frescuras de multiprocessing)
    print("Carregando modelo...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = MODEL_NAME,
        max_seq_length = MAX_SEQ_LENGTH,
        dtype = None,
        load_in_4bit = False,
        load_in_8bit = True,
    )
    FastLanguageModel.for_inference(model) # Ativa otimizações nativas
    print("Modelo pronto! Vamos processar em lotes.\n")

    # 2. Carregar Prompts
    try:
        with open("prompts_en.txt", "r", encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print("Cadê o arquivo 'prompts_en.txt', Gabriel?")
        return

    # 3. Processamento em Lote (O Segredo da Velocidade sem vLLM)
    # O tokenizer precisa saber que há padding (preenchimento) à esquerda para gerar corretamente em lote
    tokenizer.padding_side = "left"
    
    # Prepara o arquivo de saída
    with open("outputs_batch.txt", "w", encoding="utf-8") as f:
        
        # Barra de progresso baseada no número total de prompts
        prog_bar = tqdm(total=len(prompts), desc="Gerando em Lotes")

        for batch_prompts in chunks(prompts, BATCH_SIZE):
            # Formata o lote atual com o template de chat
            batch_formatted = []
            for p in batch_prompts:
                msgs = [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": p}
                ]
                batch_formatted.append(
                    tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                )

            # Tokeniza o lote inteiro de uma vez (envia para GPU)
            inputs = tokenizer(
                batch_formatted, 
                return_tensors="pt", 
                padding=True, 
                truncation=True,
                max_length=MAX_SEQ_LENGTH
            ).to("cuda")

            # GERAÇÃO (Aqui a mágica acontece para 4 prompts de uma vez)
            # Usamos 'generate' padrão do Torch, que é super estável
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                use_cache=True,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )

            # Decodifica e salva
            # Precisamos cortar a parte do prompt da resposta
            input_len = inputs.input_ids.shape[1]
            generated_tokens = outputs[:, input_len:]
            decoded_texts = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

            for prompt_orig, resp in zip(batch_prompts, decoded_texts):
                f.write(f"### Prompt:\n{prompt_orig}\n\nResposta:\n{resp}\n\n{'-'*60}\n\n")
                f.flush() # Salva no disco imediatamente

            prog_bar.update(len(batch_prompts))

    print(f"\n[Sucesso] Finalizado! Verifique 'outputs_batch.txt'.")

if __name__ == "__main__":
    main()