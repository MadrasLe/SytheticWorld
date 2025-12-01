# Proposta de Melhores Métodos de Geração de Dados Sintéticos

Esta proposta descreve métodos avançados para melhorar a qualidade, diversidade e complexidade dos dados sintéticos gerados por LLMs, indo além da simples geração "Prompt -> Resposta".

## 1. Evol-Instruct (Evolução de Instruções)

Este método, popularizado pelo modelo WizardLM, visa aumentar a complexidade das instruções (prompts) antes de gerar a resposta.

*   **Como funciona**:
    1.  Comece com uma instrução simples (ex: "Explique o que é fotossíntese").
    2.  Use o LLM para reescrever a instrução tornando-a mais complexa. As estratégias de evolução incluem:
        *   **Aprofundamento**: Adicionar requisitos de raciocínio profundo.
        *   **Adicionar Restrições**: Exigir um formato específico, tamanho, ou estilo.
        *   **Concretização**: Pedir exemplos específicos ou aplicações práticas.
        *   **Aumentar Raciocínio**: Pedir explicações passo-a-passo.
    3.  Gere a resposta para a *instrução evoluída*.

*   **Vantagem**: Cria um dataset com exemplos mais desafiadores e ricos, melhorando a capacidade do modelo de seguir instruções complexas.

## 2. Self-Refinement (Auto-Refinamento)

Este método foca na qualidade da resposta gerada, simulando um processo de revisão humana.

*   **Como funciona**:
    1.  Gere uma resposta inicial para o prompt (Draft 1).
    2.  Peça ao LLM para *criticar* a resposta gerada (identificar erros, falta de clareza, viés, ou incompletude).
    3.  Peça ao LLM para *reescrever* a resposta baseada na crítica (Final Version).
    
*   **Vantagem**: Reduz alucinações e erros lógicos, produzindo respostas de maior qualidade e mais polidas.

## 3. Multi-Agent Debate (Debate Multi-Agente)

Utiliza múltiplos "agentes" (instâncias do LLM com personas diferentes) para discutir uma resposta.

*   **Como funciona**:
    1.  Agente A propõe uma resposta.
    2.  Agente B (Persona Crítica) aponta falhas.
    3.  Agente A defende ou ajusta.
    4.  Um "Juiz" decide a melhor versão ou combina os pontos.

*   **Vantagem**: Excelente para tarefas que exigem nuances, criatividade ou verificação de fatos, evitando o viés de uma única geração.

## 4. Retrieval Augmented Generation (RAG) para Geração

Usa uma base de conhecimento externa para fundamentar a geração de dados sintéticos.

*   **Como funciona**:
    1.  Dada uma query ou tópico.
    2.  Recupere documentos reais relevantes (chunks de PDFs, Wikipédia, etc.).
    3.  Peça ao LLM para gerar pares de Perguntas e Respostas baseados *exclusivamente* no texto recuperado.

*   **Vantagem**: Garante que os dados sintéticos sejam factuais e baseados em conhecimento real, ideal para treinar modelos em domínios específicos (Direito, Medicina).

---

## Implementação Proposta

Neste repositório, implementamos exemplos práticos dos dois primeiros métodos (que não requerem infraestrutura complexa externa):

1.  `evol_instruct_gen.py`: Script que implementa a evolução de prompts.
2.  `self_refinement_gen.py`: Script que implementa o ciclo de geração -> crítica -> refinamento.

Ambos utilizam a biblioteca `unsloth` para manter a eficiência e compatibilidade com o ambiente atual.
