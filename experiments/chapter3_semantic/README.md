# Chapter 3 Oracle-Semantic Pilot

This folder contains a cheap go/no-go experiment before modifying the full
Diffusion-QL online trainer or training Qwen3-VL.

## What it tests

Using held-out Town03 episodes from `data/easycarla_offline_dataset.hdf5`, it
compares:

1. a state-only action decision network;
2. the same task with a 7-d **oracle expert semantic** condition;
3. shuffled and zero-semantic controls.

The oracle semantic is generated from the expert trajectory 2 seconds in the
future:

- maneuver: keep lane / move left / move right;
- speed mode: accelerate / cruise / decelerate / stop.

This is an **upper-bound behavioral-cloning proxy**, not final evidence that
online RL reward or closed-loop CARLA performance improves. Future information
is used only to construct the oracle label. The later Qwen model must predict
that label from current BEV without access to the future.

## Run

```powershell
& 'D:\Anaconda\envs\carlaenv\python.exe' `
  experiments/chapter3_semantic/oracle_semantic_pilot.py `
  --device cuda --epochs 5 `
  --output-dir outputs/chapter3_semantic/oracle_pilot
```

## Go/no-go interpretation

Continue to full conditional Diffusion-QL if:

- oracle semantics reduce held-out action MSE/MAE;
- lateral or longitudinal decision accuracy improves;
- shuffled semantics make the semantic model worse, showing the semantic branch
  is actually used.

If not, redesign semantic labels, thresholds, scene balance, or fusion before
training Qwen3-VL.
