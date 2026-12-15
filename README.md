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

O [guia de experiências](README_experiments.md) descreve os comandos para os treinos completos. Para acompanhar os treinos realizados com `train.py` no TensorBoard, usar `tensorboard --logdir runs`.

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

Os notebooks incluem os gráficos e as tabelas. É possível consultá-los sem repetir os treinos.

1. [Exploração do ambiente original](notebooks/01_baseline_exploration.ipynb)
2. [Afinação de hiperparâmetros e resultados no ambiente original](notebooks/02_results_analysis.ipynb)
3. [Comparação dos três ambientes](notebooks/03_modified_analysis.ipynb)

## Referências

- Gymnasium: https://github.com/Farama-Foundation/Gymnasium
- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
- Criar um ambiente personalizado: https://gymnasium.farama.org/introduction/create_custom_env/
- Algoritmos do SB3 e espaços suportados: https://stable-baselines3.readthedocs.io/en/master/guide/algos.html
