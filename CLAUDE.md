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
1. **Estado** — `TaxiFeatureObservation` (feito): inteiro 0–499 → vetor de 11 floats (linha/4, coluna/4, one-hot passageiro (5), one-hot destino (4)). Ordinais normalizados, categóricos em one-hot. **Retirada do modificado em 2026-12-12** (piora a aprendizagem; ver testes abaixo); a modificação do estado passa a ser o combustível acrescentado à one-hot.
2. **Desafio + Estado** — `TaxiFuel(env, capacity, station)` (feito, aplicar por cima de `TaxiFeatureObservation`): cada movimento gasta 1 (mesmo contra parede); apanhar/largar não gastam; entrar no posto enche o depósito (automático); tentar mover com depósito vazio termina o episódio (`info["out_of_fuel"]`). Combustível/capacidade vai como 12.º valor da observação. Não altera a recompensa.
   - Regra para justificar a capacidade: **a menor capacidade em que todas as 300 tarefas iniciais continuam resolúveis** (BFS sobre (estado, combustível)). Posto (2,2) → 8 (83% das tarefas obrigam a abastecer, +0.21 passos em média vs. ótimo sem limite). Posto (0,2) → 12 (31% obrigam a abastecer, +0.64 passos). Com o posto no centro e capacidade ≥10 o limite quase não muda nada (o centro está nos caminhos mais curtos).
   - Default atual: posto (2,2), capacidade 8. Testar também (0,2)/12. Ação "abastecer" (7.ª ação) fica para testar depois.
   - Agente aleatório com capacidade 8: fica sem combustível em 100% dos episódios, 0% de entregas.
3. **Recompensa** — `TaxiRewardShaping(env, out_of_fuel_penalty=-20, shaping=True, gamma=0.99, illegal_action_penalty=None, keep_potential_on_failure=False)` (feito, aplicar por cima de `TaxiFuel`). Partes independentes para ablação (as duas últimas e `out_of_fuel_penalty="stranded"` acrescentadas em 2026-12-12, ver testes abaixo):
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

## Testes de 2026-12-12: o que falhou, o que funcionou e porquê

Tabela com todos os treinos exploratórios (122 runs, configuração e métricas finais de treino): `results/diagnostics_2026-12-12.csv`. Métricas = média dos últimos 100 episódios de treino (não é a avaliação determinística). Mudanças ao desenho de 2026-12-06:

1. **Hiperparâmetros por defeito do SB3 não aprendem o Taxi** (nem o original): DQN, PPO e A2C a 0% de entregas com 300k passos; PPO/A2C a 0% mesmo com 2M passos e entropia 0.1/0.3. O ambiente está correto (determinístico; Q-learning tabular chega a 100%).
   - **DQN ajustado** resolve o original (100%, 3 seeds, ~100–250k passos): `{"learning_rate":0.001,"buffer_size":50000,"learning_starts":1000,"batch_size":64,"target_update_interval":1000,"exploration_fraction":0.3,"exploration_final_eps":0.02}`.
   - **PPO** que funcionou (com `--n-envs 8`): `{"n_steps":128,"batch_size":256,"n_epochs":4,"learning_rate":0.001,"ent_coef":0.01}`. **A2C** (com `--n-envs 8`): `{"n_steps":8,"learning_rate":0.001,"ent_coef":0.01}`. Com 8 envs são muito rápidos (2M passos em ~10 min).
2. **Armadilha do −10 (apanhar/largar ilegais)**: PPO/A2C aprendem cedo a nunca usar apanhar/largar (ilegais em quase todos os estados) e nunca descobrem uma entrega; o DQN escapa graças ao ε-greedy. Com `illegal_action_penalty=-1`, PPO e A2C passam a 100% no Taxi sem combustível (PPO com shaping chega aos 90% 2,4× mais depressa: 78k vs 189k passos). O Taxi dá `info["action_mask"]`, mas o SB3 ignora-o (só o `MaskablePPO` do sb3-contrib o usa).
3. **Observação por características (`features`) piora muito** a aprendizagem (DQN: 0% sem combustível; one-hot: 100%). Com 500 estados, a one-hot funciona como tabela; com coordenadas a rede tem de aprender paredes/caminhos. **Retirada do ambiente modificado** (fica como resultado da ablação). O modificado passa a ser one-hot + combustível (501 valores) + recompensa.
4. **Ficar sem combustível de propósito** ("suicídio"): com −1 por passo, quem não sabe entregar prefere acabar o episódio cedo. Penalização −20 não chega (−29 < −200 de andar às voltas); −200 faz o PPO sobreviver mas, com ilegais a −1, ele fica parado a carregar em apanhar/largar (não gasta combustível).
   - Penalização **`"stranded"`**: custo descontado de ficar parado (−1 por passo) até ao limite de 200 passos (≈ −85 ao 9.º passo); ficar sem combustível deixa de poupar custos.
   - **Erro de desenho no shaping encontrado**: Φ = 0 nos terminais dava **bónus de até +14 ao ficar sem combustível** longe do objetivo (Φ ≤ 0). `keep_potential_on_failure=True` mantém o potencial do último estado ao falhar (sem bónus; equivale a uma penalização extra proporcional à distância).
5. **Resultados no modificado (capacidade 8, posto (2,2)), configuração K = `stranded` + shaping + `keep_potential_on_failure` + ilegais −1**: PPO 98% / 86% (2 seeds, 2M), A2C 91% / 87% (2 seeds, 2M), **DQN ~20%** (500k). Ilegais −3/−5 pioram PPO/A2C e não salvam o DQN.
   - O DQN aprende o modificado (97%/95%, 2 seeds, 1M) com **sem penalização de combustível + shaping (+ keep_potential), ilegais −10**; a penalização −20 atrapalha o DQN (0%/43%/0%). O que estraga o DQN na configuração K é a penalização grande de uma vez (`stranded`), não as ilegais.
   - **Não há uma recompensa que sirva aos três.**
6. Ladder do notebook (PPO por defeito, 200k): 0% em todos os degraus (mostra o efeito dos valores por defeito, não das modificações).
7. **Teste rápido K vs D com os hiperparâmetros escolhidos pelo Joe (2026-12-13)**, 1M passos, seed 42, 1 env, avaliação determinística em 1000 episódios (seeds 20000–20999); runs `*_jhpK_s42` / `*_jhpD_s42`:

   | | K (stranded + ilegais −1) | D (sem penalização + ilegais −10) |
   |---|---|---|
   | DQN (`exploration_fraction=0.5`) | 0% (fica 200 passos a carregar em apanhar/largar, que não gastam combustível) | 97,4% (13 passos) |
   | PPO (`ent_coef=0.3`) | 80,0% (~38 passos, várias ilegais) | 0% (fica sem combustível ao 9.º passo) |
   | A2C (por defeito) | 86,4% (~35 passos, várias ilegais) | 0% (fica sem combustível ao 10.º passo) |

   O padrão cruza-se por família (Q-learning vs. otimização da política). Na K a taxa de entrega é boa, mas a recompensa original é má (−170 a −210), porque as ilegais a −1 deixam de importar ao agente. Parte do ganho da K vem das ilegais a −1, que também ajudariam no original (dizer na apresentação).

**Decisão (2026-12-13):** o final corre com as **duas** recompensas, como dois ambientes (`modified_k`, `modified_d` em `envs.factory.MODIFIED_CONFIGS`), para os três algoritmos: tabela algoritmo × recompensa. O antigo `--env modified` da pipeline (−20, ilegais −10) foi retirado. No `train.py` o preset `--env modified` continua a ser só a lista de modificações (`fuel reward`); a recompensa vem das opções da linha de comandos.

**Final com 5 seeds (43–47), taxa de sucesso determinística (%), média ± desvio entre seeds** (resumos: `runs/baseline_pipeline/final/summary_*.csv`, refazer com `--summarise-only`):

| | Original | K | D |
|---|---|---|---|
| DQN default | 2,4 ± 3,4 | 75,0 ± 17,4 | 90,7 ± 7,3 |
| DQN `exploration_05` | 81,1 ± 25,8 | 12,6 ± 9,0 | 90,7 ± 9,8 |
| PPO default | 0 | 85,2 ± 20,2 | 0 |
| PPO `entropy_030` | 83,1 ± 6,8 | 51,0 ± 13,2 | 3,6 ± 6,2 |
| A2C default | 0 | 82,7 ± 7,6 | 0 |

Recompensa original média: na K entre −150 e −1340 (muitas ilegais a −1 pelo caminho, 35–175 passos); na D o DQN fica perto do ótimo (−1 a −4, ~20 passos).

- Com a K, os valores por defeito do SB3 passam a aprender; as configurações escolhidas no original (mais exploração) pioram nela: **os hiperparâmetros afinados no original não se transferem**. Com a D, o PPO/A2C ficam sem combustível ao ~9.º passo; o DQN aprende com as duas configurações. O teste rápido (DQN 0% na K) era só da `exploration_05`.
- **Variância entre seeds:** os maus resultados isolados (DQN `exploration_05` s45 no original: 39,8%; PPO default s44 na K: 49,5%) não são seeds "más": as curvas (`learning_curve.csv`) chegaram a 90–100% e caíram nos últimos 100–150k passos. O modelo final é uma fotografia de uma política que oscila. Por isso foram **acrescentadas as seeds 46 e 47** ao final (5 seeds; Henderson et al. 2018 recomendam ≥5) e a apresentação deve mostrar curvas com média ± desvio entre seeds.

Ideias para a apresentação: armadilha do −10; features piores que one-hot; suicídio por falta de combustível; bónus do shaping nos terminais de falha; recompensas diferentes favorecem algoritmos diferentes; hiperparâmetros não se transferem entre ambientes; oscilação da política no fim do treino.

## Velocidade de treino (medido em 2026-12-11, portátil, 8 núcleos lógicos)

- O ambiente modificado faz ~6.700 passos/s; o gargalo é a rede neuronal (PyTorch em CPU), não o ambiente.
- PPO ~250–320 passos/s, A2C ~230, DQN ~380 (1 processo, `torch.set_num_threads(1)`), com os hiperparâmetros por defeito.
- Corrigido em 2026-12-12: com `--n-envs 8` e rollouts curtos, PPO/A2C fazem 2M passos em ~10 min (~3.000 passos/s, PC de casa, 8 treinos em paralelo); a medição anterior era com os rollouts por defeito.
- Estratégia: correr vários treinos em paralelo (1 processo por seed/algoritmo) e usar a máquina mais potente para os treinos pesados.

## Treino

- `train.py --algo {ppo,a2c,dqn} --env {original,modified} --seed N` (ver docstring para `--timesteps`, `--n-envs`, `--hp` JSON, `--tag`, `--penalty` (número ou `stranded`), `--no-shaping`, `--illegal-penalty`, `--keep-potential`, `--capacity`, `--station`).
- **Modificações independentes** (pedido do Joe, 2026-12-11): `--mods features fuel reward` (qualquer subconjunto) em vez de `--env`; `--env original` = nenhuma, `--env modified` = `fuel reward` (sem `features` desde 2026-12-12). Em `make_taxi_env(mods=[...])` igual (`make_taxi_env("original")` continua a funcionar). Combustível sem `features` usa `TaxiOneHotObservation` (one-hot de 500, a mesma representação que o SB3 usa no original) e acrescenta o combustível (501 valores).
- Nomes dos runs: `<algo>_<original|modified|features+fuel|...>[_pen20-shp|_penstr-shp|_shp][_ill1][_kp]_<tag>_s<seed>`. Os runs `ppo_modified_*` da 1.ª ablação e da ladder são de antes de 2026-12-12, quando `modified` ainda tinha `features` (o `.json` em `models/` regista as modificações).
- Lotes extra no `run_batch.py`: `ladder` (original → +features → +fuel → +reward, cumulativo) e `single` (cada modificação sozinha); `--algo` escolhe o algoritmo (PPO por defeito).
- Divisão de trabalho: o Joe fez a pipeline de treino/avaliação partilhada (ver secção abaixo), que substitui o `evaluate.py` previsto.
- Ambientes construídos sempre via `envs.make_taxi_env` (treino e avaliação iguais); `TaxiEpisodeStats` é o wrapper mais exterior.
- Saídas: `models/<run>.zip` + `.json` (configuração), `runs/<run>/` (TensorBoard + `progress.csv`). Métricas `taxi/*`: delivery_rate, out_of_fuel_rate, original_return, episode_length, illegal_actions (média dos últimos 100 episódios).
- `torch.set_num_threads(1)`: 1 núcleo por treino; correr vários em paralelo (6 em paralelo no portátil → ~400 passos/s cada).
- `run_batch.py {ablation,final}`: lança vários `train.py` em paralelo (`--jobs`, por defeito metade dos núcleos lógicos), `--seeds`, `--timesteps`, `--shard i/n` para dividir entre máquinas, `--extra "..."` para argumentos comuns, `--dry-run`. Salta runs cujo `models/<run>.zip` já existe (retomar = correr outra vez). Log de cada run em `logs/<run>.log`.
- Cada processo leva ~15–20 s só a importar o torch (custo fixo, desprezável em treinos de minutos).
- PC de casa: i5-12400F (6 núcleos / 12 threads) → `--jobs 6` (pode testar-se 8).

## Pipeline partilhada do Joe (`experiments.py` + `baseline_pipeline.py`, decidido em 2026-12-12)

- Protocolo oficial de afinação e avaliação final **nos dois ambientes**; o `train.py`/`run_batch.py` fica para a exploração rápida (ablação da recompensa, ladder). Protocolo completo em `README_experiments.md`.
- **Resultados do Joe no original (pilot + select + final feitos, no git):** escolhidos `DQN exploration_05` (`exploration_fraction=0.5`), `PPO entropy_030` (`ent_coef=0.3`), `A2C default` (todas as 16 configurações de A2C a 0%). Final (seeds 43–45, taxa de sucesso determinística): DQN default 4,0 ± 3,8%; **DQN exploration_05 78,9 ± 33,9%** (100 / 96,8 / 39,8); PPO default 0%; **PPO entropy_030 83,5 ± 2,7%**; A2C default 0%.
- **Decidido (2026-12-13), proposta do Joe:** comparação controlada, com os mesmos hiperparâmetros escolhidos no original, 1M passos e as mesmas seeds nos ambientes modificados (`--stage final --env modified_k` / `modified_d`). A proposta anterior de mudar a grelha e acrescentar `n_envs` foi abandonada. Os testes do `train.py` ficam como material de análise (porquê).
- Etapas: `smoke` → `pilot` (1M passos, seed 42, 29 configurações: DQN 3, PPO 13, A2C 13; validação nas seeds 20000–20999) → `select` (escolhe 1 configuração por algoritmo **no original**, escreve `experiment_selection.json`) → `final` (default + escolhida, seeds 43–47 (46 e 47 acrescentadas em 2026-12-13), teste nas seeds 30000–30999).
- Alterações nossas (branch `shared-pipeline`): `--env modified` (`envs.factory.make_modified_env`); recompensa original na avaliação (`mean_original_reward`, é esta que se compara); gamma do agente passado ao shaping (`env_gamma`); `--jobs N`, `--shard i/n`, `--move-incomplete`, `--summarise-only`.
- Cuidado: o nome do ambiente identifica os runs já feitos, por isso **não mudar `MODIFIED_CONFIGS` a meio de uma etapa** (os runs antigos seriam reaproveitados sem aviso).
- Velocidade medida em 2026-12-12 (PC de casa i5-12400F, 6 em paralelo, com avaliações; o portátil é mais lento): DQN ~860 passos/s, PPO ~620, A2C ~580 → 20–30 min por treino de 1M passos; `pilot` de um ambiente (29 runs) ≈ 2,5 h com `--jobs 6`.
## Plano até à entrega (definido em 2026-12-11, atualizado em 2026-12-13)

1. ~~Ablação da recompensa~~ feita (e muitos testes extra, ver acima); ~~fixar a recompensa do modificado~~: duas, K e D.
2. ~~`pilot` + `select` + `final` no original~~ (Joe).
3. `final` em `modified_k` e `modified_d` (15 treinos cada, ~1,5 h por máquina): PC e notebook, um ambiente cada.
4. Gráficos da comparação feitos: `python plot_results.py` → `figures/learning_curves.png`, `success_rate.png`, `original_reward.png` (lê as pastas do final; cores do notebook do Joe, escurecidas para o fundo preto). Faltam GIFs de episódios. O Joe está a fazer os notebooks de metodologia e de análise do original.
5. Opcional: baseline Q-learning tabular (argumento "redes neuronais justificáveis").
6. Apresentação. Fio condutor: o desenho da recompensa interage com a família do algoritmo (Q-learning vs. otimização da política); ver testes acima.

**Próximo passo (2026-12-13):** correr o `final` em `modified_k` (PC) e `modified_d` (notebook), fazer push das pastas e juntar os resultados com `--summarise-only`.

## Setup numa máquina nova

```bash
py -3.12 -m venv .venv        # Windows (python3.12 em Linux/macOS)
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```
No PyCharm, apontar o interpretador para `.venv\Scripts\python.exe`.

## Git

Ignorados (ver `.gitignore`): `.idea/`, HTML/`_files` do Moodle, `logs/`, `videos/`, modelos do `train.py`, checkpoints e TensorBoard.

**Resultados partilhados pelo git (decidido em 2026-12-12)**, em vez de copiar pastas entre máquinas:
- `runs/*/progress.csv` e `models/*.json` (runs do `train.py`: ablação, ladder).
- Em `runs/baseline_pipeline/`: `config.json`, os CSV e `final_model.zip` de cada run (desde 2026-12-15 o `experiments.py` só exige `config.json`, `summary.csv`, `evaluation.csv` e `learning_curve.csv` para reconhecer runs completas; o zip de entrega leva sem `train.monitor.csv` (~76 MB) nem os modelos do pilot).
- Ficam fora: `smoke/`, `_logs/`, `_incomplete/` e os `summary_*.csv`/`aggregate_*.csv` de cada etapa (cada máquina escreve os seus, dariam conflitos); refazê-los com `--summarise-only` depois do `git pull`.
- Cada máquina só faz commit das suas pastas; `git pull --rebase` antes do `git push`.

## Estado atual

- [x] Ambiente Python configurado e testado
- [x] Escolher ambiente base: Taxi-v4
- [x] Definir modificações
- [x] Implementar modificações (observação, combustível, recompensa)
- [x] Testes exploratórios do treino (2026-12-12)
- [x] Fixar a configuração final do modificado (duas recompensas: K e D)
- [x] Escolher os 3 algoritmos (DQN, PPO, A2C)
- [x] Afinação de hiperparâmetros (pilot do Joe no original)
- [x] Avaliação final no original (seeds 43–45)
- [ ] Avaliação final nos modificados e comparação
- [ ] Apresentação
