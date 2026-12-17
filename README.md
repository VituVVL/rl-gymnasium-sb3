# rl-gymnasium-sb3

ISIA 2026/27 (FCUP, CC3042), Assignment 2: **Customising Gymnasium Environments and Implementing Reinforcement Learning Agents with Stable-Baselines3**.

## Objetivo

Comparar o desempenho de três algoritmos de aprendizagem por reforço do Stable-Baselines3 no Taxi-v4 do Gymnasium e em duas variantes. Estudámos de que forma a gestão do combustível e as alterações às recompensas afetam a aprendizagem e a entrega dos passageiros.

## Etapas do trabalho

1. **Ambiente** — Partimos do Taxi-v4 e criámos duas variantes com combustível limitado, abastecimento automático no centro do mapa e recompensas que têm em conta a distância ao objetivo.
2. **Agentes** — Testámos 32 configurações de DQN, PPO e A2C no ambiente original. Selecionámos uma configuração por algoritmo e mantivemos os valores por defeito como referência. No A2C, a configuração selecionada coincidiu com a de referência.
3. **Avaliação e análise** — Comparámos as mesmas cinco configurações nos três ambientes. Medimos a taxa de sucesso, a recompensa original, a duração dos episódios e a frequência com que o táxi ficou sem combustível.

## Configuração das experiências

| Ambiente | Combustível | Penalização adicional por falta de combustível | Recompensa por ação ilegal |
|---|---|---|---:|
| Original | Sem limite | Não se aplica | −10 |
| Variante K | 8 unidades | Custo descontado dos passos restantes até ao limite do episódio | −1 |
| Variante D | 8 unidades | Nenhuma | −10 |

Na fase final, realizámos **75 treinos** (3 ambientes × 5 configurações × 5 *seeds* de treino, de 43 a 47). Cada treino teve cerca de um milhão de passos, com avaliações de 100 episódios a cada 50 000 passos e uma avaliação final de 1 000 episódios.

## Alterações ao ambiente

As alterações são *wrappers* do Gymnasium em `envs/wrappers.py`, montados por `envs/factory.py` (`make_taxi_env`, `MODIFIED_CONFIGS`). O treino e a avaliação constroem os ambientes sempre pelas mesmas funções.

| O que muda | Implementação | Descrição |
|---|---|---|
| Espaço de estados | `TaxiOneHotObservation` + `TaxiFuel` | O estado (0–499) passa a um vetor one-hot de 500 valores, igual ao que o SB3 usa no original, e junta-se o nível de combustível entre 0 e 1 (501 valores). |
| Desafio extra | `TaxiFuel(capacity=8, station=(2, 2))` | Cada movimento gasta 1 unidade, mesmo contra uma parede; apanhar e largar não gastam. Passar pelo posto, no centro do mapa, enche o depósito. Mover com o depósito vazio termina o episódio (`info["out_of_fuel"]`). |
| Recompensa | `TaxiRewardShaping` | *Shaping* baseado em potencial (Ng, Harada & Russell, 1999): `F = γ·Φ(s') − Φ(s)`, com `Φ` = −(distância que falta ao serviço, respeitando as paredes). Mantém o potencial quando o depósito fica vazio (sem bónus por falhar). Por cima, a penalização por ficar sem combustível e a recompensa das ações ilegais, que distinguem as variantes K e D (tabela acima). |

A capacidade de 8 é a menor em que as 300 tarefas iniciais continuam resolúveis (`analysis/fuel_capacity.py`, pesquisa em largura sobre estado e combustível). Com ela, 83% das tarefas obrigam a abastecer. A recompensa original fica guardada em `info["original_reward"]`, para comparar os três ambientes na mesma escala. `TaxiEpisodeStats` regista as métricas de cada episódio (entregas, falta de combustível, ações ilegais).

### Porque há duas variantes

Antes da fase final, fizemos 122 treinos exploratórios com `train.py` e `run_batch.py` (configurações e métricas em `results/diagnostics_2026-12-12.csv`; configurações de cada treino em `models/*.json`). Destes testes saíram as decisões de desenho:

- Com −10 nas ações ilegais, o PPO e o A2C aprendem cedo a nunca apanhar nem largar e não descobrem nenhuma entrega. Com −1, passam a aprender.
- Com −1 por passo e sem penalização, ficar sem combustível de propósito acaba o episódio mais cedo e custa menos. A penalização *stranded* cobra o custo dos passos que faltariam até ao limite de 200.
- Com `Φ = 0` nos estados finais, ficar sem combustível longe do objetivo dava um bónus de até +14. Daí a opção `keep_potential_on_failure`.
- Uma observação com coordenadas (`TaxiFeatureObservation`, 11 valores) piorou muito a aprendizagem: o mesmo DQN passou de 100% para 0% de entregas. Ficou o one-hot.
- Nenhuma recompensa serviu aos três algoritmos: a K favorece o PPO e o A2C, a D o DQN. Por isso, a fase final usa as duas.

## Principais resultados

Taxa de sucesso na avaliação final (1 000 episódios, ações determinísticas), média ± desvio-padrão entre as cinco *seeds* de treino:

| Algoritmo e configuração | Original | Variante K | Variante D |
|---|---:|---:|---:|
| DQN por defeito | 2,4 ± 3,4% | 75,0 ± 17,4% | 90,7 ± 7,3% |
| DQN `exploration_fraction=0.5` | 81,1 ± 25,8% | 12,6 ± 9,0% | 90,7 ± 9,8% |
| PPO por defeito | 0% | 85,2 ± 20,2% | 0% |
| PPO `ent_coef=0.3` | 83,1 ± 6,8% | 51,0 ± 13,2% | 3,6 ± 6,2% |
| A2C por defeito | 0% | 82,7 ± 7,6% | 0% |

- **A recompensa interage com a família do algoritmo.** Na K os três aprendem; na D só o DQN, e o PPO e o A2C ficam sem combustível ao 9.º–10.º passo.
- **Os hiperparâmetros afinados no original não se transferem.** Na K, a configuração escolhida tira 62 pontos percentuais ao DQN e 34 ao PPO.
- **A taxa de sucesso sozinha engana.** Na K os agentes entregam, mas com muitas ações ilegais pelo caminho (recompensa original entre −152 e −1 337); na D o DQN fica perto do ótimo (−0,6).

A análise completa está no notebook 03 e na apresentação (`Apresentacao.pdf`, entregue junto com o código).

## Contribuições

| Elemento | Contribuição |
|---|---|
| Joseph | Exploração do ambiente original, desenvolvimento da pipeline de treino e avaliação, afinação de hiperparâmetros e análise dos resultados de referência. |
| Victor | Implementação das duas variantes do ambiente e realização das experiências nos ambientes modificados. |
| Rodrigo | Avaliação final e comparação dos resultados entre os três ambientes. |
| Marvin | Preparação da apresentação e revisão dos resultados finais. |

## Instalação

O projeto utiliza **Python 3.12**. Na raiz do repositório, criar e ativar o ambiente virtual com os comandos correspondentes ao sistema operativo.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux e macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Instalação das dependências**

```bash
python -m pip install -r requirements.txt
```

Os agentes utilizam redes pequenas (`MlpPolicy`) e foram treinados em CPU.

## Execução

Para abrir os notebooks localmente, executar `jupyter lab`. Para testar os três algoritmos no ambiente original, executar o seguinte comando.

```bash
python experiments.py --stage smoke --env original
```

O [guia de experiências](README_experiments.md) descreve o protocolo e os comandos dos treinos completos (`experiments.py`).

Os treinos exploratórios usam `train.py`, que treina um único modelo e aceita cada modificação em separado (`--mods features fuel reward`) e as opções da recompensa (`--penalty`, `--illegal-penalty`, `--keep-potential`, `--no-shaping`). Por exemplo, a variante K e a D com PPO:

```bash
python train.py --algo ppo --env modified --penalty stranded --illegal-penalty -1 --keep-potential --timesteps 1000000 --seed 0
python train.py --algo ppo --env modified --penalty 0 --keep-potential --timesteps 1000000 --seed 0
```

O `run_batch.py` lança vários `train.py` em paralelo (ablação da recompensa, uma modificação de cada vez). A docstring de cada script lista todas as opções. Para acompanhar estes treinos no TensorBoard, usar `tensorboard --logdir runs`.

Os resultados dos 75 treinos finais estão em `runs/baseline_pipeline/final/`. Os comandos seguintes refazem as tabelas, os gráficos e os GIFs a partir desses resultados, sem treinar de novo (cerca de um minuto).

```bash
python experiments.py --stage final --env original --summarise-only
python experiments.py --stage final --env modified_k --summarise-only
python experiments.py --stage final --env modified_d --summarise-only
python plot_results.py
python plot_original_summary.py
python make_gifs.py
```

## Estrutura do repositório

| Pasta ou ficheiro | Conteúdo |
|---|---|
| `envs/` | Criação dos ambientes e alterações ao Taxi-v4 |
| `baseline_pipeline.py` | Funções de treino e avaliação |
| `experiments.py` | Execução das experiências preliminares e finais |
| `experiment_selection.json` | Configurações selecionadas no ambiente original |
| `runs/baseline_pipeline/` | Resultados por treino, curvas de aprendizagem e modelos finais |
| `plot_results.py`, `plot_original_summary.py` e `figures/` | Geração e armazenamento dos gráficos comparativos |
| `make_gifs.py` e `figures/gifs/` | Episódios de exemplo dos modelos finais |
| `notebooks/` | Exploração do ambiente original e análise dos resultados |
| `analysis/` e `results/` | Análise da capacidade do depósito e resultados exploratórios |
| `train.py`, `run_batch.py` e `models/` | Treinos adicionais, execução em lote e configurações dos modelos |

## Como consultar os resultados

Os notebooks estão guardados com as saídas (gráficos e tabelas), por isso podem ser lidos sem os executar. Os notebooks 02 e 03 só leem os resultados em `runs/baseline_pipeline/` e correm em poucos segundos; o 01 treina um DQN (alguns minutos).

1. [Exploração do ambiente original](notebooks/01_baseline_exploration.ipynb): espaços de observação e de ações, interação manual com o ambiente, agente aleatório (4,8% de sucesso em 10 000 episódios), DQN por defeito com 100 000 passos (0% de sucesso: fica parado contra uma parede) e a primeira versão da pipeline de treino e avaliação, que deu origem a `baseline_pipeline.py`.
2. [Afinação de hiperparâmetros e resultados no ambiente original](notebooks/02_results_analysis.ipynb): as 32 configurações da fase preliminar, a sensibilidade a cada hiperparâmetro, a seleção (`experiment_selection.json`) e a avaliação final no original com cinco *seeds*.
3. [Comparação dos três ambientes](notebooks/03_modified_analysis.ipynb): taxa de sucesso com intervalos de confiança, recompensa original, passos, ações ilegais e falta de combustível, modos de falha, curvas de aprendizagem e oscilação da política no fim do treino, transferência dos hiperparâmetros, testes de Welch com correção de Holm e conclusões.

Os gráficos usados na apresentação estão em `figures/` (refazê-los com os comandos da secção [Execução](#execução)).

## Referências

- Gymnasium: https://github.com/Farama-Foundation/Gymnasium
- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
- Criar um ambiente personalizado: https://gymnasium.farama.org/introduction/create_custom_env/
- Algoritmos do SB3 e espaços suportados: https://stable-baselines3.readthedocs.io/en/master/guide/algos.html
- Ng, A. Y., Harada, D. & Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. *ICML*.
- Henderson, P. et al. (2018). Deep Reinforcement Learning that Matters. *AAAI*.
