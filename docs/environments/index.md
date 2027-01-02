---
title: Environments
_disableAffix: true
---

# Environments

The 23 manuals cover classic control, Box2D, toy text and MuJoCo. The gallery plays 24 recorded episodes.
Select a cartridge to see its seed, step count and return. **Read the manual** opens the corresponding page.
[Compare performance](../performance.md) across all 23 environments.

Gym.NET 1.0.1 registers 44 ids backed by environment classes. Of these, 43 run on the bundled engines.
[Pusher-v4](mujoco/pusher.md#v4) raises `ImportError` with MuJoCo 4.0.0. Use `Pusher-v5` instead.
Another 19 [compatibility registrations](../guides/getting_started.md#typed-and-untyped) reproduce Gymnasium's import errors.

Two more families have API references. [Phys2d](xref:Gym.Environments.Envs.Phys2d) includes `phys2d/CartPole-v0`,
`phys2d/CartPole-v1` and `phys2d/Pendulum-v0`. [Tabular](xref:Gym.Environments.Envs.Tabular) includes
`tabular/Blackjack-v0` and `tabular/CliffWalking-v0`. Both implement Gymnasium's JAX environments in C#.

[!INCLUDE [The environment gallery](../website-src/includes/arcade.md)]
