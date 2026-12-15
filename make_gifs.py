"""Record GIFs of episodes played by the final models (deterministic actions).

Each frame shows the Taxi render plus a header with the step, the fuel level
(modified environments) and the last event (delivery, illegal action, out of fuel).
The fuel station is outlined in yellow.

Usage:
    python make_gifs.py            # writes the GIFs listed in CLIPS to figures/gifs/
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import A2C, DQN, PPO

from gymnasium.envs.toy_text.taxi import CELL_SIZE, GRID_ORIGIN

from envs.factory import MODIFIED_CONFIGS, make_taxi_env

FINAL_DIR = Path("runs/baseline_pipeline/final")
OUT_DIR = Path("figures/gifs")
ALGOS = {"DQN": DQN, "PPO": PPO, "A2C": A2C}
HEADER = 44
FRAME_MS = 350
HOLD_FRAMES = 6

# (output name, environment, algorithm, config, training seed, what to look for)
CLIPS = [
    ("dqn_d_delivery", "modified_d", "DQN", "default", 43, "refuel_delivery"),
    ("ppo_d_out_of_fuel", "modified_d", "PPO", "default", 43, "out_of_fuel"),
    ("dqn_original_delivery", "original", "DQN", "exploration_05", 43, "delivery"),
]


def make_env(env_name: str, gamma: float):
    if env_name == "original":
        return make_taxi_env("original", render_mode="rgb_array")
    return make_taxi_env(mods=("fuel", "reward"), gamma=gamma, render_mode="rgb_array",
                         **MODIFIED_CONFIGS[env_name])


def find_fuel_wrapper(env):
    while env is not None:
        if hasattr(env, "fuel") and hasattr(env, "capacity"):
            return env
        env = getattr(env, "env", None)
    return None


def font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def draw_frame(rgb: np.ndarray, step: int, fuel, capacity, station, event: str) -> Image.Image:
    img = Image.fromarray(rgb)
    w, h = img.size
    canvas = Image.new("RGB", (w, h + HEADER), (0, 0, 0))
    canvas.paste(img, (0, HEADER))
    d = ImageDraw.Draw(canvas)
    if station is not None:
        r, c = station
        x0 = GRID_ORIGIN[0] + c * CELL_SIZE[0]
        y0 = HEADER + GRID_ORIGIN[1] + r * CELL_SIZE[1]
        d.rectangle([x0 + 3, y0 + 3, x0 + CELL_SIZE[0] - 4, y0 + CELL_SIZE[1] - 4],
                    outline=(255, 170, 0), width=4)
    text = f"Passo {step}"
    if fuel is not None:
        text += f"   Combustível {fuel}/{capacity}"
    d.text((12, 10), text, fill=(247, 247, 247), font=font(22))
    if event:
        colour = (0, 230, 118) if event == "Entregue" else (255, 120, 90)
        d.text((w - 12, 10), event, fill=colour, font=font(22), anchor="ra")
    return canvas


def play(model, env, seed: int):
    """Play one episode; return frames and a summary of what happened."""
    fuel_w = find_fuel_wrapper(env)
    station = fuel_w.station if fuel_w else None
    capacity = fuel_w.capacity if fuel_w else None
    obs, info = env.reset(seed=seed)
    frames = [draw_frame(env.render(), 0, info.get("fuel"), capacity, station, "")]
    refuelled = illegal = delivered = out_of_fuel = False
    prev_fuel, step, done = info.get("fuel"), 0, False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        step += 1
        done = terminated or truncated
        r_orig = info.get("original_reward", reward)
        fuel = info.get("fuel")
        event = ""
        if r_orig == -10:
            illegal, event = True, "Ação ilegal"
        if r_orig == 20:
            delivered, event = True, "Entregue"
        if info.get("out_of_fuel"):
            out_of_fuel, event = True, "Sem combustível"
        if fuel is not None and prev_fuel is not None and fuel > prev_fuel:
            refuelled, event = True, "Abasteceu"
        prev_fuel = fuel
        frames.append(draw_frame(env.render(), step, fuel, capacity, station, event))
    frames += [frames[-1]] * HOLD_FRAMES
    return frames, dict(refuelled=refuelled, illegal=illegal, delivered=delivered,
                        out_of_fuel=out_of_fuel, steps=step)


def wanted(kind: str, s: dict) -> bool:
    return {
        "refuel_delivery": s["delivered"] and s["refuelled"] and not s["illegal"],
        "out_of_fuel": s["out_of_fuel"],
        "delivery": s["delivered"] and not s["illegal"],
    }[kind]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, env_name, algo, config, train_seed, kind in CLIPS:
        run = FINAL_DIR / f"{env_name}_{algo}_{config}_seed{train_seed}_1000000"
        model = ALGOS[algo].load(run / "final_model.zip", device="cpu")
        env = make_env(env_name, model.gamma)
        for seed in range(30000, 31000):  # the final test seeds
            frames, summary = play(model, env, seed)
            if wanted(kind, summary):
                break
        else:
            print(f"{name}: no episode of kind {kind!r} found")
            continue
        out = OUT_DIR / f"{name}.gif"
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0)
        print(f"{out}: seed {seed}, {summary}")
        env.close()


if __name__ == "__main__":
    main()
