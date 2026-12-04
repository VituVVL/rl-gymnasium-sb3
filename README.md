# rl-gymnasium-sb3

ISIA 2026/27 (FCUP, CC3042), Assignment 2: **Customising Gymnasium Environments and Implementing Reinforcement Learning Agents with Stable-Baselines3**.

> **Entrega: 14 de dezembro de 2026.**
>
> Estado: início do trabalho. Este README está incompleto e vai sendo atualizado à medida que avançamos.

## Objetivo

Pegar num ambiente existente do [Gymnasium](https://gymnasium.farama.org/), **modificá-lo** (recompensas, novos desafios, espaço de estados), treinar agentes com **três algoritmos** do [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) e **comparar** o desempenho no ambiente modificado com o ambiente original.

## Etapas (segundo o enunciado)

1. **Ambiente**
   - Escolher um ambiente do Gymnasium (classic control, Box2D, etc.).
   - Identificar modificações relevantes: alterar recompensas, introduzir desafios extra, modificar o espaço de estados.
   - Implementar as modificações mantendo a compatibilidade com a interface do Gymnasium.
2. **Agentes**
   - Escolher 3 algoritmos do SB3 (ex.: PPO, DQN, A2C, SAC, TD3, DDPG; depende do tipo de espaço de ações).
   - Treinar os agentes no ambiente modificado.
   - Afinar hiperparâmetros e documentar as alterações e os motivos.
3. **Avaliação e análise**
   - Várias execuções (várias seeds) para obter resultados estatisticamente significativos.
   - Comparar ambiente original vs. modificado, e os algoritmos entre si.
   - Apresentação final: modificações, algoritmos, hiperparâmetros, resultados e discussão.

## Decisões em aberto

- [ ] Ambiente base: _a definir_
- [ ] Modificações ao ambiente: _a definir_
- [ ] Os 3 algoritmos: _a definir_
- [ ] Métricas de avaliação e número de seeds: _a definir_
- [ ] Divisão de tarefas no grupo: _a definir_

## Instalação

Requer Python 3.12. Todos no grupo devem usar esta versão.

O comando `python` usa a versão que estiver por omissão na máquina, por isso o venv é criado indicando a versão explicitamente:

```bash
# Windows
py -3.12 -m venv .venv
.venv\Scripts\activate
# Linux/macOS
python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

O PyTorch instalado por omissão é a versão CPU, que chega para políticas `MlpPolicy` (com redes pequenas, o SB3 é normalmente mais rápido em CPU).

Para acompanhar os treinos no TensorBoard:

```bash
tensorboard --logdir logs
```

## Estrutura

```
docs/    enunciado e notebooks das aulas práticas (Gymnasium QuickStart, SB3 tutorial)
```

## Referências

- Gymnasium: https://github.com/Farama-Foundation/Gymnasium
- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
- Criar um ambiente personalizado: https://gymnasium.farama.org/introduction/create_custom_env/
- Algoritmos do SB3 e espaços suportados: https://stable-baselines3.readthedocs.io/en/master/guide/algos.html
