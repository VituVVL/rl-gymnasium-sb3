# CLAUDE.md

Contexto do projeto para sessões de trabalho neste repositório.

## O projeto

Trabalho de grupo (4 pessoas) da UC ISIA 2026/27 (FCUP, CC3042), Assignment 2.
Enunciado: `docs/Assignment 2_Description_moodle2627.png`. O HTML do Moodle fica só localmente (gitignored).

Tarefa: escolher um ambiente Gymnasium, modificá-lo (recompensas, desafios extra, espaço de estados), treinar 3 algoritmos do SB3, afinar hiperparâmetros, avaliar com várias seeds e comparar ambiente original vs. modificado. Entrega final é uma apresentação.

**Prazo de entrega: 2026-12-15 (terça-feira; adiado de 14 para 15).** Em 2026-12-04 o trabalho ainda estava no início (só setup).

## Como trabalhar com o grupo

- Avançar passo a passo e explicar o que é feito; o grupo quer perceber o trabalho, não receber tudo pronto.
- Não fazer várias etapas de uma vez sem combinar.
- Nunca escrever em ficheiros, README, comentários ou commits que algo foi feito por um assistente de IA. Não adicionar linhas de co-autoria nos commits.
- Comunicação em português; código, nomes de variáveis e docstrings em inglês.

## Ambiente técnico

- Python 3.12 (versão comum ao grupo), venv em `.venv/` (gitignored). Dependências em `requirements.txt`.
- Versões verificadas: gymnasium 1.4.0, stable-baselines3 2.9.2, torch 2.15.0+cpu, Box2D 2.3.10.
- torch é CPU (a máquina tem RTX 5060, mas para MlpPolicy o CPU basta). Usar `device="cpu"`.
- Windows + PyCharm. Ao ler os notebooks via Python, a consola usa cp1252: reconfigurar stdout para utf-8.

## Material de apoio em `docs/`

- `Gymnasium QuickStart.ipynb`: API (`make`, `reset`, `step`, `render`), espaços, wrappers, Q-learning em Blackjack, e criação de ambiente personalizado (GridWorldEnv, registo, `check_env`, armadilhas de design de recompensa).
- `SB3 tutorial.ipynb`: LunarLander-v3 com A2C, PPO e DQN; guardar/carregar modelos; logging com TensorBoard.

## Notas técnicas

- Modificar ambientes: via `gym.Wrapper`/`RewardWrapper`/`ObservationWrapper` ou subclasse do ambiente original. Validar com `stable_baselines3.common.env_checker.check_env`.
- Algoritmos vs. espaço de ações: DQN só Discrete; SAC/TD3/DDPG só Box (contínuo); PPO/A2C ambos.
- Para comparar original vs. modificado de forma justa, avaliar também com a recompensa/métrica original (ex.: taxa de sucesso), não só com a recompensa modificada.

## Ambiente escolhido: Taxi (decidido em 2026-12-04)

**`Taxi-v4`** (na gymnasium 1.4 o `Taxi-v3` dá erro de versão obsoleta; o v4 corrige `is_rainy`/`fickle_passenger`).
- Grelha 5x5, 4 locais (R, G, Y, B). Observação `Discrete(500)`: um inteiro que codifica (linha, coluna, local do passageiro, destino); `env.unwrapped.decode(s)` devolve os 4 valores.
- Ações `Discrete(6)`: sul, norte, este, oeste, apanhar, largar. Recompensa: -1 por passo, +20 entrega, -10 apanhar/largar ilegal. Limite de 200 passos.
- Escolhido porque é mais aberto a modificações e o progresso da aprendizagem é fácil de ver (`render_mode="ansi"`/`"rgb_array"`; métricas: taxa de entrega, passos até entregar, ações ilegais).
- Algoritmos previstos: DQN, PPO, A2C (ações discretas). O SB3 converte observações `Discrete` para one-hot automaticamente.
- Ponto a discutir na apresentação: o Taxi original resolve-se com Q-learning tabular; as modificações devem tornar as redes neuronais justificáveis.
- Usar modificações próprias (wrappers/subclasse), e não só os parâmetros existentes (`is_rainy`, `fickle_passenger`).

Alternativas descartadas: LunarLander (o grupo quer diferenciar-se, muitos grupos vão usá-lo); FrozenLake (mais simples); CartPole (demasiado fácil); MountainCar (recompensa esparsa).

Divisão sugerida: 1 pessoa nas modificações do ambiente, 2 nos treinos e na afinação dos algoritmos, 1 no script de avaliação, nos gráficos e na apresentação.

## Modificações decididas (2026-12-06)

Código em `envs/wrappers.py`.
1. **Estado** — `TaxiFeatureObservation` (feito): inteiro 0–499 → vetor de 11 floats (linha/4, coluna/4, one-hot passageiro (5), one-hot destino (4)). Ordinais normalizados, categóricos em one-hot.
2. **Desafio + Estado** — `TaxiFuel(env, capacity, station)` (feito, aplicar por cima de `TaxiFeatureObservation`): cada movimento gasta 1 (mesmo contra parede); apanhar/largar não gastam; entrar no posto enche o depósito (automático); tentar mover com depósito vazio termina o episódio (`info["out_of_fuel"]`). Combustível/capacidade vai como 12.º valor da observação. Não altera a recompensa.
   - Regra para justificar a capacidade: **a menor capacidade em que todas as 300 tarefas iniciais continuam resolúveis** (BFS sobre (estado, combustível)). Posto (2,2) → 8 (83% das tarefas obrigam a abastecer, +0.21 passos em média vs. ótimo sem limite). Posto (0,2) → 12 (31% obrigam a abastecer, +0.64 passos). Com o posto no centro e capacidade ≥10 o limite quase não muda nada (o centro está nos caminhos mais curtos).
   - Default atual: posto (2,2), capacidade 8. Testar também (0,2)/12. Ação "abastecer" (7.ª ação) fica para testar depois.
   - Agente aleatório com capacidade 8: fica sem combustível em 100% dos episódios, 0% de entregas.
3. **Recompensa** — `TaxiRewardShaping(env, out_of_fuel_penalty=-20, shaping=True, gamma=0.99)` (feito, aplicar por cima de `TaxiFuel`). Duas partes independentes para ablação:
   - Penalização ao ficar sem combustível (`0` desliga).
   - Shaping baseado em potencial (Ng, Harada & Russell 1999): `F = γ·Φ(s') − Φ(s)`, `Φ = −distância que falta ao serviço` (táxi→passageiro→destino, ou táxi→destino com passageiro a bordo; distâncias reais com paredes). Usar a distância *total* evita castigar o "apanhar". Φ = 0 em estados terminais; truncagem por tempo não é terminal. `gamma` tem de ser igual ao do algoritmo.
   - `info["original_reward"]` guarda a recompensa original (para comparar ambientes na mesma escala).
   - Testado: a soma descontada do shaping é exatamente −Φ(s₀) em episódios terminados (erro 1e-14).
   - Não é garantido que os dois juntos sejam melhores: a penalização não ajuda a exploração (o agente aleatório nunca entrega); o shaping provavelmente é o mais importante. Decidir por ablação curta com PPO (nenhum / só penalização / só shaping / ambos, 2–3 seeds).
   - **Ideia do professor para experimentar (2026-12-11):** recompensa por progresso em vez de por potencial: **-1 por cada movimento que não aproxima do objetivo, 0 por cada movimento que aproxima**, com **penalizações diferentes para as duas fases** (fase 1: táxi → passageiro; fase 2: passageiro a bordo → destino). O professor avisou que o design da recompensa é a parte de mais tentativa e erro. Objetivo: comparar com o shaping por potencial (mesmo que não seja melhor, torna o trabalho mais robusto).
     - Implementar como modo alternativo no `TaxiRewardShaping` (ex.: `shaping="progress"`, com `phase1_penalty`, `phase2_penalty`), e juntar como configuração extra na ablação do `run_batch.py`.
     - Decidir: substitui o -1 por passo do Taxi original ou soma-se a ele? E as ações apanhar/largar (não são movimentos)?
     - A comparar: não é baseado em potencial, por isso **pode mudar a política ótima** (o teorema não se aplica). Com combustível, o desvio ao posto conta como "não aproximar" e é penalizado, o que pode desincentivar abastecer. É uma boa discussão para a apresentação.
     - Distâncias: reutilizar `grid_distances` (respeita paredes).
Extra só se sobrar tempo: paredes aleatórias (exige subclasse, a tabela `P` é pré-calculada).

## Velocidade de treino (medido em 2026-12-11, portátil, 8 núcleos lógicos)

- O ambiente modificado faz ~6.700 passos/s; o gargalo é a rede neuronal (PyTorch em CPU), não o ambiente.
- PPO ~250–320 passos/s, A2C ~230, DQN ~380 (1 processo, `torch.set_num_threads(1)`). Vetorizar (8 envs) quase não ajuda.
- Estratégia: correr vários treinos em paralelo (1 processo por seed/algoritmo) e usar a máquina mais potente para os treinos pesados.

## Treino

- `train.py --algo {ppo,a2c,dqn} --env {original,modified} --seed N` (ver docstring para `--timesteps`, `--hp` JSON, `--tag`, `--penalty`, `--no-shaping`, `--capacity`, `--station`).
- **Modificações independentes** (pedido do Joe, 2026-12-11): `--mods features fuel reward` (qualquer subconjunto) em vez de `--env`; `--env original` = nenhuma, `--env modified` = todas. Em `make_taxi_env(mods=[...])` igual (`make_taxi_env("original")` continua a funcionar). Combustível sem `features` usa `TaxiOneHotObservation` (one-hot de 500, a mesma representação que o SB3 usa no original) e acrescenta o combustível (501 valores).
- Nomes dos runs: `<algo>_<original|modified|features+fuel|...>[_pen20-shp|_shp]_<tag>_s<seed>`.
- Lotes extra no `run_batch.py`: `ladder` (original → +features → +fuel → +reward, cumulativo) e `single` (cada modificação sozinha); `--algo` escolhe o algoritmo (PPO por defeito).
- Divisão de trabalho: o Joe está a fazer a pipeline de treino/avaliação no ambiente original (resultados de referência) na branch dele; foi-lhe sugerido usar `train.py`/`run_batch.py` e focar-se no `evaluate.py` e nos gráficos.
- Ambientes construídos sempre via `envs.make_taxi_env` (treino e avaliação iguais); `TaxiEpisodeStats` é o wrapper mais exterior.
- Saídas: `models/<run>.zip` + `.json` (configuração), `runs/<run>/` (TensorBoard + `progress.csv`). Métricas `taxi/*`: delivery_rate, out_of_fuel_rate, original_return, episode_length, illegal_actions (média dos últimos 100 episódios).
- `torch.set_num_threads(1)`: 1 núcleo por treino; correr vários em paralelo (6 em paralelo no portátil → ~400 passos/s cada).
- `run_batch.py {ablation,final}`: lança vários `train.py` em paralelo (`--jobs`, por defeito metade dos núcleos lógicos), `--seeds`, `--timesteps`, `--shard i/n` para dividir entre máquinas, `--extra "..."` para argumentos comuns, `--dry-run`. Salta runs cujo `models/<run>.zip` já existe (retomar = correr outra vez). Log de cada run em `logs/<run>.log`.
- Cada processo leva ~15–20 s só a importar o torch (custo fixo, desprezável em treinos de minutos).
- PC de casa: i5-12400F (6 núcleos / 12 threads) → `--jobs 6` (pode testar-se 8).

## Plano até à entrega (definido em 2026-12-11)

1. Ablação da recompensa (PPO, 4 configs × 2–3 seeds) + ver quantos passos são precisos → fixar config final.
2. Afinação de hiperparâmetros (grelha pequena por algoritmo, ambiente modificado).
3. Treinos finais: 3 algoritmos × 2 ambientes × 5 seeds, divididos pelas máquinas.
4. `evaluate.py`: episódios determinísticos com seeds fixas; taxa de entregas, retorno original, passos, sem combustível; média ± desvio entre seeds → CSV.
5. Gráficos (curvas de aprendizagem a partir de `progress.csv`, barras das métricas finais) e GIFs de episódios (antes/depois do treino).
6. Opcional: baseline Q-learning tabular (argumento "redes neuronais justificáveis").
7. Apresentação.

**Próximo passo:** ablação da recompensa (correr em casa, máquina mais potente).

## Setup numa máquina nova

```bash
py -3.12 -m venv .venv        # Windows (python3.12 em Linux/macOS)
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```
No PyCharm, apontar o interpretador para `.venv\Scripts\python.exe`.

## Git

Ignorados (ver `.gitignore`): `.idea/`, HTML/`_files` do Moodle, saídas de treino (`models/`, `logs/`, `runs/`, `*.zip`, `videos/`). Resultados finais pequenos (CSV, figuras) podem ir para o repositório.

## Estado atual

- [x] Ambiente Python configurado e testado
- [x] Escolher ambiente base: Taxi-v4
- [x] Definir modificações
- [x] Implementar modificações (observação, combustível, recompensa)
- [ ] Escolher os 3 algoritmos e treinar
- [ ] Afinação de hiperparâmetros
- [ ] Avaliação com várias seeds e comparação
- [ ] Apresentação
