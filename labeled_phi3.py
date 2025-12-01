
# !pip install -q -U transformers accelerate

import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import time

# 2. Configuração do Modelo PHI-3 (O que você pediu)
model_id = "microsoft/Phi-3-mini-4k-instruct"

print(f"Foco total no Phi-3. Carregando o modelo '{model_id}'...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    trust_remote_code=True,
    quantization_config=bnb_config,
)

tokenizer = AutoTokenizer.from_pretrained(model_id)

print("\nModelo Phi-3 carregado. Vamos resolver isso.")

# 3. Preparação dos Dados (Do jeito certo)
try:
    # Lê o seu arquivo, usando ponto e vírgula, como definido antes.
    df = pd.read_csv('amostra_para_rotular.csv', sep=';')

    # GARANTE QUE VAI LER SÓ A COLUNA 'texto'
    if 'texto' not in df.columns:
        raise ValueError("ERRO: O arquivo CSV não tem uma coluna chamada 'texto'.")

    df_para_rotular = df[['texto']].copy() # Pega SÓ a coluna de texto
    print(f"Arquivo CSV lido. Encontradas {len(df_para_rotular)} linhas na coluna 'texto' para rotular.")

except FileNotFoundError:
    print("ERRO: O arquivo 'amostra_para_rotular.csv' não foi encontrado.")
    df_para_rotular = pd.DataFrame()

# 4. Loop de Rotulagem com a CORREÇÃO DEFINITIVA
if not df_para_rotular.empty:
    resultados = []

    for index, row in df_para_rotular.iterrows():
        texto_original = str(row['texto'])
        texto_curto = texto_original[:8000]

        messages = [
            {"role": "user", "content": """Você é um assistente de curadoria de dados. Sua tarefa é classificar a qualidade do texto a seguir.
    O texto deve ser classificado como 'BOM' se for bem escrito e informativo.
    O texto deve ser classificado como 'RUIM' se for spam, mal escrito, tóxico, ou sem sentido.
    Responda APENAS com a palavra 'BOM' ou 'RUIM'.

    TEXTO:
    """ + texto_curto},
        ]

        try:
            input_ids = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt"
            ).to(model.device)

            # A CORREÇÃO ESTÁ AQUI: 'use_cache=False' desliga o cache problemático.
            outputs = model.generate(
                input_ids,
                max_new_tokens=5,
                use_cache=False,  # <--- CORREÇÃO DO BUG
                eos_token_id=tokenizer.eos_token_id,
            )

            response_ids = outputs[0][input_ids.shape[-1]:]
            resposta_modelo = tokenizer.decode(response_ids, skip_special_tokens=True).strip().upper()

            if "BOM" in resposta_modelo:
                rotulo_final = 1
                print(f"Linha {index}: Processada -> Rótulo: BOM")
            elif "RUIM" in resposta_modelo:
                rotulo_final = 0
                print(f"Linha {index}: Processada -> Rótulo: RUIM")
            else:
                rotulo_final = -1
                print(f"Linha {index}: Processada -> Resposta inválida: '{resposta_modelo}'")

            resultados.append(rotulo_final)

        except Exception as e:
            print(f"Linha {index}: ERRO ao processar - {e}")
            resultados.append(-1)

    # 5. Salvar os Resultados
    df_para_rotular['rotulo_ia_phi3'] = resultados
    df_para_rotular.to_csv('amostra_rotulada_phi3.csv', index=False, sep=';')

    print("\nProcesso de rotulagem com Phi-3 concluído!")
    print("Os resultados estão no arquivo 'amostra_rotulada_phi3.csv'")