---
description: Compare Gym.NET and Gymnasium 1.4.0 across 23 environments by steps per second, speedup and managed bytes allocated per step.
_disableAffix: true
---

# Performance

Across 23 environments, Gym.NET processed **1.1× to 48.3×** as many steps per second as Gymnasium 1.4.0.
One step applies one action. A single episode can span many steps.

**Speedup** is Gym.NET's step rate divided by Gymnasium's. **Allocations** show the managed bytes Gym.NET
allocated per step. Each environment links to its original benchmark.

<div class="gn-benchmarks">
<label class="gn-benchmark-sort" hidden>Sort by
<select class="form-select form-select-sm">
<option value="3">Speedup, highest first</option>
<option value="1">Gym.NET steps/s, highest first</option>
<option value="2">Gymnasium steps/s, highest first</option>
<option value="4">Bytes per step, lowest first</option>
<option value="0">Environment, A–Z</option>
</select>
</label>

| Environment | Gym.NET<br>steps/s | Gymnasium<br>steps/s | Speedup | Allocations<br>bytes/step |
|---|---:|---:|---:|---:|
| [Pendulum-v1](environments/classic_control/pendulum.md#performance) | 396,405 | 8,202 | 48.3× | 1,249 |
| [Acrobot-v1](environments/classic_control/acrobot.md#performance) | 167,022 | 9,337 | 17.9× | 4,060 |
| [MountainCar-v0](environments/classic_control/mountain_car.md#performance) | 235,340 | 25,335 | 9.3× | 3,199 |
| [CartPole-v1](environments/classic_control/cart_pole.md#performance) | 233,393 | 36,519 | 6.4× | 3,262 |
| [FrozenLake-v1](environments/toy_text/frozen_lake.md#performance) | 199,458 | 31,299 | 6.4× | 4,284 |
| [Taxi-v4](environments/toy_text/taxi.md#performance) | 146,906 | 25,615 | 5.7× | 4,690 |
| [Blackjack-v1](environments/toy_text/blackjack.md#performance) | 66,271 | 17,185 | 3.9× | 18,656 |
| [BipedalWalker-v3](environments/box2d/bipedal_walker.md#performance) | 9,878 | 2,609 | 3.8× | 2,651 |
| [InvertedPendulum-v5](environments/mujoco/inverted_pendulum.md#performance) | 51,631 | 14,437 | 3.6× | 11,823 |
| [Reacher-v5](environments/mujoco/reacher.md#performance) | 37,015 | 10,419 | 3.6× | 13,624 |
| [MountainCarContinuous-v0](environments/classic_control/mountain_car_continuous.md#performance) | 92,571 | 28,942 | 3.2× | 11,193 |
| [CliffWalking-v1](environments/toy_text/cliff_walking.md#performance) | 322,604 | 102,118 | 3.2× | 3,952 |
| [InvertedDoublePendulum-v5](environments/mujoco/inverted_double_pendulum.md#performance) | 25,659 | 8,212 | 3.1× | 13,039 |
| [LunarLander-v3](environments/box2d/lunar_lander.md#performance) | 37,290 | 12,085 | 3.1× | 4,886 |
| [Hopper-v5](environments/mujoco/hopper.md#performance) | 12,505 | 5,810 | 2.2× | 15,941 |
| [CarRacing-v3](environments/box2d/car_racing.md#performance) | 222 | 115 | 1.9× | 8,931 |
| [Swimmer-v5](environments/mujoco/swimmer.md#performance) | 17,104 | 9,360 | 1.8× | 16,764 |
| [HalfCheetah-v5](environments/mujoco/half_cheetah.md#performance) | 19,269 | 11,509 | 1.7× | 15,427 |
| [Walker2d-v5](environments/mujoco/walker2d.md#performance) | 8,518 | 5,453 | 1.6× | 16,960 |
| [Pusher-v5](environments/mujoco/pusher.md#performance) | 14,025 | 9,115 | 1.5× | 15,005 |
| [Ant-v5](environments/mujoco/ant.md#performance) | 4,011 | 2,937 | 1.4× | 21,032 |
| [Humanoid-v5](environments/mujoco/humanoid.md#performance) | 3,702 | 2,840 | 1.3× | 28,171 |
| [HumanoidStandup-v5](environments/mujoco/humanoid_standup.md#performance) | 2,034 | 1,798 | 1.1× | 25,565 |

</div>

## How we measured

The benchmark samples a random action, calls `Step` and resets the environment when the episode ends.
The timer includes those resets. It excludes agent training and separate calls to `Render`. CarRacing still
draws an image on every step because the image is its observation.

For each environment, both implementations ran on the same machine after a two-second warm-up.
The table shows median steps per second for .NET 10 in Release mode and CPython 3.12.
Hardware and the work per step vary, so compare the two rates within each row.

- **November 24, 2026** — MountainCarContinuous, Blackjack, CliffWalking and the eleven MuJoCo environments.
  Each implementation ran three five-second rounds, alternating between Gym.NET and Gymnasium.
- **November 25, 2026** — The other nine environments ran on a Linux machine with an Intel Xeon E5-2690 v2.
  Five Gym.NET rounds alternated with four Gymnasium rounds. The [1.0.1 release notes](releases/RELEASE_1.0.1.md#-performance)
  describe the machine and allocation measurements.

The original benchmarks report allocations only for Gym.NET. The figures exclude native memory.

To measure throughput on your machine, use [`Performance.BenchmarkStep`](xref:Gym.Utils.Performance.BenchmarkStep*)
or Gymnasium's [`benchmark_step`](https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/utils/performance.py).
