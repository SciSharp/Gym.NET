---
title: Environments
_disableAffix: true
---

# Environments

Gym.NET registers 44 environment ids in six families: classic control, phys2d (Gymnasium's JAX classic control,
`phys2d/CartPole-v0`, `phys2d/CartPole-v1` and `phys2d/Pendulum-v0`, with XLA's float32 programs written in C#), Box2D,
toy text, MuJoCo and tabular (Gymnasium's two JAX envs, `tabular/Blackjack-v0` and `tabular/CliffWalking-v0`, with JAX's
part written in C#). The gallery plays 24 of them as the showreel recorded them. Select a cartridge to watch it on the
screen with the episode's seed, steps and return and how to play it; READ THE MANUAL opens the env's page, which the
sidebar also lists by family.

[!INCLUDE [The environment gallery](../website-src/includes/arcade.md)]
