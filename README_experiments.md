# Taxi — Protocolo experimental

## Objetivo

Comparar DQN, PPO e A2C no Taxi-v4 original e em duas variantes modificadas, utilizando a mesma pipeline, os mesmos hiperparâmetros por algoritmo, o mesmo orçamento de interações e as mesmas métricas. A afinação é uma experiência controlada, não uma pesquisa exaustiva.

Ficheiros principais: `baseline_pipeline.py` (treino e avaliação de um modelo), `experiments.py` (plano das etapas, execução em paralelo e resumos) e `envs/` (ambientes). Versões de referência: Python 3.12, Gymnasium 1.4.0, SB3 2.9.2 e PyTorch 2.15.0+cpu. A instalação está no [README](README.md).

## Ambientes

| `--env` | Descrição |
|---|---|
| `original` | Taxi-v4 sem alterações |
| `modified_k` | One-hot + combustível + recompensa K |
| `modified_d` | One-hot + combustível + recompensa D |

As duas variantes usam a mesma tarefa: depósito de 8 unidades, posto de abastecimento em (2,2), observação com o one-hot do estado e o nível de combustível (501 valores) e shaping baseado em potencial, que mantém o potencial quando o depósito fica vazio (sem bónus por falhar). Diferem na recompensa (definidas em `envs.factory.MODIFIED_CONFIGS`):

- **K:** ficar sem combustível custa −1 por passo até ao limite de tempo (descontado, "stranded"); apanhar/largar ilegais custam −1.
- **D:** sem penalização por ficar sem combustível; apanhar/largar ilegais mantêm o −10 original.

A pipeline passa o `gamma` de cada configuração ao ambiente, para o shaping usar o mesmo gamma do agente (`env_gamma` no `config.json`). A avaliação guarda também a recompensa do Taxi original (`original_reward` em `evaluation.csv`, `mean_original_reward` nos resumos), que é a que se compara entre ambientes.

As opções `features` e `fuel` (observação por características, com e sem combustível) continuam disponíveis, mas ficaram fora da comparação final porque pioraram muito a aprendizagem nos testes exploratórios (`results/diagnostics_2026-12-12.csv`). Para um ambiente novo: `--env-factory modulo:funcao --env-name NOME`, em que a função devolve uma nova instância do ambiente a cada chamada.

**Sucesso:** a função `taxi_success` conta a entrega usando `info['is_success']` ou, na sua ausência, `terminated`, mas exclui `info['out_of_fuel']`. Um ambiente com outros tipos de falha terminal deve devolver `is_success` ou indicar uma função própria com `--success-fn modulo:funcao`, com assinatura `(terminated, truncated, info)`.

## Etapas

| Parâmetro | `smoke` | `pilot` | `final` |
|---|---|---|---|
| Passos de treino pedidos | 2 000 | 1 000 000 | 1 000 000 |
| Seeds de treino | 42 | 42 | 43–47 |
| Avaliação periódica | 5 episódios a cada 1 000 passos | 100 episódios a cada 50 000 passos | 100 episódios a cada 50 000 passos |
| Avaliação no fim | 10 episódios | 1 000 episódios, seeds 20 000–20 999 (validação) | 1 000 episódios, seeds 30 000–30 999 (teste) |
| Checkpoints | a cada 1 000 passos | a cada 250 000 passos | a cada 250 000 passos |

Em todas as etapas: `MlpPolicy`, ações determinísticas na avaliação, CPU. As avaliações periódicas usam as seeds 12 000 em diante. No PPO, o treino pode ultrapassar ligeiramente o número de passos pedido, por causa do comprimento dos rollouts.

### 1. Teste de funcionamento

```bash
python experiments.py --stage smoke --env original
```

Verifica os três algoritmos em poucos segundos. Não utilizar estes resultados na comparação.

### 2. Afinação no ambiente original (`pilot`)

32 configurações com a seed 42 (definidas em `CONFIGURATIONS` no `experiments.py`): 3 de DQN (`exploration_fraction` 0,1 / 0,3 / 0,5), 13 de PPO e 16 de A2C (taxa de aprendizagem, `ent_coef`, `gamma`, `n_steps` e combinações). As configurações `default` usam os valores por defeito do SB3; nas restantes muda-se só o que o nome indica.

```bash
python experiments.py --stage pilot --env original --dry-run   # ver o plano sem treinar
python experiments.py --stage pilot --env original --jobs 6
```

### 3. Seleção

```bash
python experiments.py --stage select
```

Escolhe uma configuração por algoritmo com a maior taxa de sucesso na validação do original; em caso de empate, usa a maior recompensa média e depois o menor número médio de passos (num empate exato, fica a configuração por defeito). Escreve `experiment_selection.json` com as escolhas e os resultados que as justificam. Escolhidas: DQN `exploration_05`, PPO `entropy_030` e A2C `default`. As mesmas configurações são usadas nos três ambientes; as melhores para os ambientes modificados podem ser outras, o que é uma limitação discutida na apresentação.

### 4. Avaliação final

```bash
python experiments.py --stage final --env original --jobs 6
python experiments.py --stage final --env modified_k --jobs 6
python experiments.py --stage final --env modified_d --jobs 6
```

Repete a configuração por defeito e a escolhida de cada algoritmo (5 configurações; no A2C coincidem) com as cinco seeds de treino: 25 treinos por ambiente, 75 no total. Não usar os resultados do teste final para voltar a escolher hiperparâmetros.

Opções úteis:

```bash
python experiments.py --stage final --env modified_k --jobs 6 --shard 0/2      # máquina 1: metade dos treinos
python experiments.py --stage final --env modified_k --jobs 6 --shard 1/2      # máquina 2: a outra metade
python experiments.py --stage final --env modified_k --summarise-only          # refazer os CSV depois de juntar pastas
python experiments.py --stage final --env modified_k --jobs 6 --move-incomplete  # retomar depois de uma interrupção
```

Com `--jobs` maior que 1, a saída de cada treino vai para `runs/baseline_pipeline/<etapa>/_logs/<run>.log` e a consola mostra uma linha por treino terminado. `--move-incomplete` move as pastas de treinos interrompidos para `<etapa>/_incomplete/` (não apaga nada) e volta a treiná-los. Referência medida num i5-12400F (12 threads) com 6 treinos em paralelo: ~860 passos/s (DQN) e ~600 passos/s (PPO, A2C), ou seja 20–30 min por treino de 1M passos.

Repetir um comando salta os treinos já completos com a mesma configuração (os resultados entregues são reconhecidos como completos). Uma pasta sem `summary.csv` é um treino interrompido: o comando para e pede para a mover (ou usar `--move-incomplete`). Mudar as regras de um ambiente obriga a usar um nome novo, porque é o nome que identifica os treinos já feitos.

## Ficheiros produzidos

```text
runs/baseline_pipeline/
├── pilot/
│   ├── original_DQN_default_seed42_1000000/
│   │   ├── config.json          configuração do treino
│   │   ├── learning_curve.csv   avaliações periódicas
│   │   ├── evaluation.csv       um episódio por linha da avaliação no fim
│   │   ├── summary.csv          métricas da avaliação no fim
│   │   ├── train.monitor.csv    episódios de treino (não incluído na entrega)
│   │   ├── checkpoint_*.zip     (não incluídos na entrega)
│   │   └── final_model.zip      (incluído só na etapa final)
│   ├── summary_original.csv
│   └── aggregate_original.csv
└── final/
```

`summary_<ambiente>.csv` tem uma linha por treino e `aggregate_<ambiente>.csv` a média e o desvio-padrão amostral entre seeds de treino. As métricas da avaliação incluem a taxa de sucesso, a recompensa média (e a original), os passos médios e a taxa de esgotamento de combustível. Nos algoritmos on-policy, os pesos só mudam depois de cada rollout, pelo que o modelo avaliado num checkpoint corresponde à última atualização concluída. O campo `training_time` inclui as avaliações periódicas; `periodic_evaluation_time` regista esse custo em separado. Os checkpoints servem para avaliação posterior e não garantem a retoma exata do treino (o replay buffer do DQN não é guardado).

Os gráficos da comparação são gerados por `plot_results.py` e `plot_original_summary.py` (pasta `figures/`) e os episódios de exemplo por `make_gifs.py` (`figures/gifs/`).

## Interpretação

A comparação principal é a taxa de sucesso. As recompensas de ambientes com funções de recompensa diferentes não são diretamente comparáveis; por isso compara-se a recompensa do Taxi original, a duração dos episódios e as ações ilegais, distinguindo falhas e entregas. O número médio de passos inclui episódios falhados; os passos só nas entregas calculam-se a partir de `evaluation.csv`.

Nas figuras: aleatório — azul; DQN — verde; PPO — laranja; A2C — roxo.

Cinco seeds de treino permitem estudar a variabilidade (Henderson et al., 2018, recomendam pelo menos cinco), mas não garantem significância estatística. A etapa `pilot`, com uma seed, é exploratória.
