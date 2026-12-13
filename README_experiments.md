# Taxi — Protocolo experimental partilhado

## Objetivo

Comparar DQN, PPO e A2C no Taxi-v4 original e nos ambientes modificados, utilizando a mesma pipeline, os mesmos hiperparâmetros por algoritmo, o mesmo orçamento de interações e as mesmas métricas. A afinação é uma experiência controlada, não uma pesquisa exaustiva.

## Instalação

Extrair os três ficheiros para a raiz do repositório, junto de `requirements.txt`:

```text
taxi/
├── baseline_pipeline.py
├── experiments.py
├── README_experiments.md
├── envs/
├── notebooks/
└── requirements.txt
```

O ficheiro `baseline_pipeline.py` é a versão já disponibilizada e testada pelo Joe no ambiente original com DQN. Não substitui `train.py` nem `run_batch.py`. Utilizar o ambiente virtual e as dependências do projeto; versões de referência: Python 3.12, Gymnasium 1.4.0, SB3 2.9.2 e PyTorch 2.15.0+cpu. Confirmar versões nas diferentes máquinas.

## 1. Teste de funcionamento (antes dos treinos)

```bash
python experiments.py --stage smoke --env original
```

Este comando verifica os três algoritmos, com 2 000 passos pedidos por treino, 5 episódios por avaliação periódica e 10 episódios na avaliação final. Não utilizar estes resultados na comparação científica. No caso de PPO, o treino pode ultrapassar o número de passos pedido, por causa do comprimento dos rollouts.

Para testar um ambiente modificado já existente:

```bash
python experiments.py --stage smoke --env fuel
```

## 2. Experiências iniciais e afinação

| Algoritmo | Configuração predefinida | Alternativa 1 | Alternativa 2 |
|---|---|---|---|
| DQN | `exploration_fraction=0.1` | `0.3` | `0.5` |
| PPO | `learning_rate=0.0003` | `0.0001` | `0.001` |
| A2C | `learning_rate=0.0007` | `0.0003` | `0.001` |

As configurações `default` usam os valores predefinidos da versão instalada do SB3. Nas alternativas, alteramos apenas o hiperparâmetro indicado. No DQN, prolongamos a exploração para aumentar a possibilidade de descobrir entregas bem-sucedidas. No PPO e A2C, investigamos o efeito da taxa de aprendizagem sobre a rapidez e a estabilidade das atualizações. Os valores alternativos são hipóteses a testar, não valores ótimos conhecidos.

| Parâmetro | Valor comum |
|---|---|
| Passos de treino pedidos por experiência | 1 000 000 |
| Semente de treino inicial | 42 |
| Avaliação periódica | 100 episódios a cada 50 000 passos, sementes 12 000–12 099 |
| Checkpoints | A cada 250 000 passos |
| Avaliação para seleção de hiperparâmetros | 1 000 episódios, sementes 20 000–20 999 |
| Política | MlpPolicy; ações determinísticas na avaliação |
| Dispositivo | CPU |

A avaliação para seleção é chamada `evaluation.csv` pela pipeline, mas nesta etapa é **validação**, não o teste final independente. Há 9 treinos por ambiente (3 algoritmos × 3 configurações), executados sequencialmente. As três configurações predefinidas correm primeiro.

Ver o plano sem iniciar o treino:

```bash
python experiments.py --env original --dry-run
```

**Ambiente original (Joe):**

```bash
python experiments.py --env original
```

**Ambientes modificados (resto do grupo):**

```bash
python experiments.py --env features
python experiments.py --env fuel
```

`features` usa `TaxiFeatureObservation`; `fuel` aplica `TaxiFuel` por cima de `TaxiFeatureObservation`, com os valores predefinidos do wrapper. Estas opções foram preparadas com base no código de 10 de dezembro. Para as novas alterações (paredes, recompensas, etc.), criar uma função que devolva uma **nova instância** do ambiente a cada chamada. Por exemplo, se existir `make_modified_env` no módulo `envs.factories`:

```bash
python experiments.py --stage smoke --env-factory envs.factories:make_modified_env --env-name modified
python experiments.py --env-factory envs.factories:make_modified_env --env-name modified
```

Os nomes `envs.factories` e `make_modified_env` são exemplos; não se presume que esses ficheiros/funções já existam. Cada configuração do ambiente deve ter um nome distinto e estável. Não alterar as regras ou a versão do ambiente a meio de uma série de experiências. Confirmar a compatibilidade das observações e ações com os três algoritmos (DQN requer ações discretas).

**Importante:** por omissão a função `taxi_success` conta a entrega usando `info['is_success']` ou, na sua ausência, `terminated`, mas exclui `info['out_of_fuel']`. Se um novo ambiente introduzir outros tipos de falha terminal, deve devolver um indicador explícito `is_success` ou fornecer uma função de sucesso através de `--success-fn modulo:funcao`, com assinatura `(terminated, truncated, info)`. Confirmar esta lógica com testes antes dos treinos. Validar também a resolubilidade dos cenários, sobretudo com paredes aleatórias e combustível limitado.

Para dividir o trabalho por algoritmo, sem alterar a metodologia:

```bash
python experiments.py --env original --algorithms DQN
```

Pode também selecionar vários algoritmos, por exemplo `--algorithms PPO A2C`. Recomenda-se que as máquinas trabalhem em ambientes ou algoritmos distintos, sem escrever simultaneamente na mesma pasta de resultados. Copiar as pastas de resultados para uma máquina central, preservando a estrutura.

### Ambientes modificados, treinos em paralelo e várias máquinas

Há dois ambientes modificados, com a mesma tarefa e duas recompensas diferentes (definidas em `envs.factory.MODIFIED_CONFIGS`). Ambos usam a observação one-hot (como no original) + combustível (capacidade 8, posto em (2,2)) + shaping baseado em potencial, que mantém o potencial quando o depósito fica vazio (sem bónus por falhar):

- `--env modified_k`: ficar sem combustível custa −1 por passo até ao limite de tempo (descontado, "stranded"); apanhar/largar ilegais custam −1. Nos testes, o PPO e o A2C aprendem e o DQN não.
- `--env modified_d`: sem penalização por ficar sem combustível; apanhar/largar ilegais mantêm o −10 original. Nos testes, o DQN aprende e o PPO e o A2C ficam sem combustível de propósito.

Corre-se a etapa `final` com os dois, para comparar como cada família de algoritmos reage à recompensa. A observação por características (`--env features`) ficou de fora porque piorou muito a aprendizagem nos testes de 2026-12-12 (ver `CLAUDE.md`). A pipeline passa o `gamma` de cada configuração ao ambiente, para o shaping usar o mesmo gamma do agente (`env_gamma` no `config.json`). A avaliação guarda também a recompensa do Taxi original (`original_reward` em `evaluation.csv`, `mean_original_reward` nos resumos), que é a que se compara entre ambientes.

```bash
python experiments.py --stage final --env modified_k --jobs 6                  # 6 treinos ao mesmo tempo, 1 núcleo cada
python experiments.py --stage final --env modified_k --jobs 6 --shard 0/2      # máquina 1: metade dos treinos
python experiments.py --stage final --env modified_k --jobs 6 --shard 1/2      # máquina 2: a outra metade
python experiments.py --stage final --env modified_k --summarise-only          # refazer os CSV depois de juntar pastas
python experiments.py --stage final --env modified_k --jobs 6 --move-incomplete  # retomar depois de uma interrupção
```

Com `--jobs` maior que 1, a saída de cada treino vai para `runs/baseline_pipeline/<etapa>/_logs/<run>.log` e a consola mostra uma linha por treino terminado. `--move-incomplete` move as pastas de treinos interrompidos para `<etapa>/_incomplete/` (não apaga nada) e volta a treiná-los. Referência medida num i5-12400F (12 threads) com 6 treinos em paralelo: ~860 passos/s (DQN) e ~600 passos/s (PPO, A2C), ou seja 20–30 min por treino de 1M passos.

## 3. Seleção comum e experiências finais

Depois de concluídas as nove experiências no ambiente **original**, executar uma única vez:

```bash
python experiments.py --stage select
```

O script escolhe uma configuração por algoritmo com base na maior taxa de sucesso na validação original; em caso de empate, usa maior recompensa média e depois menor número médio de passos. Em empate exato, mantém a primeira configuração (dando preferência à predefinida). Cria `experiment_selection.json` com as escolhas e os resultados que as justificam. Partilhar este ficheiro com todos os elementos do grupo. Esta opção mantém a configuração selecionada igual em todos os ambientes; as melhores configurações do modificado podem ser diferentes, o que é uma limitação a discutir.

Após receber o mesmo ficheiro de seleção, cada elemento executa a etapa final no ambiente que lhe foi atribuído:

```bash
python experiments.py --stage final --env original
python experiments.py --stage final --env fuel
```

Para uma configuração personalizada, manter `--env-factory` e `--env-name` usados na fase inicial. A etapa final repete as configurações predefinidas e selecionadas com **cinco novas sementes de treino (43–47; as 46 e 47 foram acrescentadas em 2026-12-13)** e 1 000 episódios de teste com sementes **30 000–30 999**, distintas das de validação. Se a configuração predefinida tiver sido selecionada, não é repetida duas vezes. Há 15–30 treinos finais por ambiente, dependendo das escolhas. Não usar os testes finais para voltar a escolher hiperparâmetros. Se o prazo não permitir todos os ambientes intermédios, priorizar o original e o modificado final; as ablações são opcionais.

## 4. Ficheiros produzidos

```text
runs/baseline_pipeline/
├── smoke/
├── pilot/
│   ├── original_DQN_default_seed42_1000000/
│   │   ├── config.json
│   │   ├── train.monitor.csv
│   │   ├── learning_curve.csv
│   │   ├── checkpoint_250000.zip
│   │   ├── checkpoint_500000.zip
│   │   ├── checkpoint_750000.zip
│   │   ├── checkpoint_1000000.zip
│   │   ├── final_model.zip
│   │   ├── evaluation.csv
│   │   └── summary.csv
│   ├── summary_original.csv
│   └── aggregate_original.csv
└── final/
```

Cada execução tem a sua pasta, com configuração, registo de treino, curvas de avaliação, modelos e resultados individuais. O script atualiza `summary_<ambiente>.csv` (uma linha por treino) e `aggregate_<ambiente>.csv` (média e desvio-padrão amostral entre sementes de treino). Com uma única semente o desvio-padrão é deixado vazio. As métricas da avaliação final incluem taxa de sucesso, recompensa média, passos médios e taxa de esgotamento de combustível. As curvas periódicas são medidas com pesos fixos e sementes de validação; nos algoritmos on-policy, a atualização dos pesos ocorre após a recolha de um rollout, pelo que o modelo avaliado num checkpoint pode corresponder à última atualização concluída. A pipeline regista o número real de passos; PPO pode exceder ligeiramente o orçamento. O campo `training_time` inclui avaliações periódicas e `periodic_evaluation_time` regista esse custo separadamente.

Repetir um comando ignora as experiências completas com a mesma configuração. Se uma execução estiver incompleta, mover a respetiva pasta para outro local antes de voltar a executar. Os checkpoints servem para avaliação posterior, não garantem retoma exata do treino (o replay buffer do DQN não é guardado).

A pasta `runs/` é ignorada pelo Git no repositório original; por isso, partilhar os CSV de síntese e curvas relevantes explicitamente, sem enviar todos os modelos. Para regenerar os CSV agregados depois de juntar resultados de máquinas diferentes, repetir o comando correspondente: as experiências completas são ignoradas e os resumos atualizados. Guardar também a versão/commit dos ambientes utilizada em cada máquina.

## 5. Interpretação

A comparação principal é a taxa de sucesso. As recompensas de ambientes com funções de recompensa diferentes não são diretamente comparáveis; utilizar também a duração dos episódios e métricas comuns, e distinguir falhas e entregas. O número médio de passos inclui episódios falhados. Para interpretar eficiência das entregas, calcular também passos médios apenas nas entregas bem-sucedidas a partir de `evaluation.csv`. O agente aleatório já avaliado no notebook é uma referência adicional; se for incluído na comparação final, avaliá-lo com as mesmas sementes de teste finais (30 000–30 999).

Nas figuras, manter as cores: aleatório — azul; DQN — verde; PPO — laranja; A2C — roxo. O script guarda os dados para produzir os gráficos, não gera automaticamente as figuras.

As três sementes finais constituem uma escolha pragmática e permitem estudar variabilidade; não garantem significância estatística. As fases iniciais com uma semente são exploratórias.
