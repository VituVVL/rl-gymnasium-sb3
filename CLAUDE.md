# CLAUDE.md

Contexto do projeto para sessões de trabalho neste repositório.

## O projeto

Trabalho de grupo (4 pessoas) da UC ISIA 2026/27 (FCUP, CC3042), Assignment 2.
Enunciado: `docs/Assignment 2_Description_moodle2627.png`. O HTML do Moodle fica só localmente (gitignored).

Tarefa: escolher um ambiente Gymnasium, modificá-lo (recompensas, desafios extra, espaço de estados), treinar 3 algoritmos do SB3, afinar hiperparâmetros, avaliar com várias seeds e comparar ambiente original vs. modificado. Entrega final é uma apresentação.

**Prazo de entrega: 2026-12-14.** Em 2026-12-04 o trabalho ainda estava no início (só setup).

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

## Recomendação de ambiente (proposta em 2026-12-04, ainda não confirmada pelo grupo)

**LunarLander** (`LunarLander-v3`, e `continuous=True` para ações contínuas):
- É o ambiente do SB3 tutorial; o código de treino já está praticamente feito.
- Tem versão discreta e contínua, o que dá mais opções de algoritmos (DQN só discreto; SAC/TD3 só contínuo; PPO/A2C ambos).
- Cada treino leva minutos em CPU (PPO resolve em ~200-500k steps). 3 algoritmos × 2 ambientes × ~5 seeds ≈ 30 treinos, divisíveis pelas 4 máquinas.
- Ideias de modificações:
  - Recompensa: penalizar mais o combustível.
  - Desafio: zona de aterragem que muda a cada episódio, ou combustível limitado.
  - Estado: ruído nos sensores ou retirar as velocidades da observação (observabilidade parcial).
- Usar modificações próprias (wrappers/subclasse), e não só os parâmetros já existentes (`enable_wind`, `gravity`), para haver trabalho real de customização.

Alternativas descartadas: CartPole (demasiado fácil, pouco para discutir); MountainCar (recompensa esparsa, risco de atrasar).

Divisão sugerida: 1 pessoa nas modificações do ambiente, 2 nos treinos e na afinação dos algoritmos, 1 no script de avaliação, nos gráficos e na apresentação.

**Próximo passo:** o grupo confirma o ambiente; depois escolher juntos as modificações e explicar como implementá-las com wrappers antes de escrever código.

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
- [ ] Escolher ambiente base (recomendado: LunarLander)
- [ ] Definir e implementar modificações
- [ ] Escolher os 3 algoritmos e treinar
- [ ] Afinação de hiperparâmetros
- [ ] Avaliação com várias seeds e comparação
- [ ] Apresentação
