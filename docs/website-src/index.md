---
_layout: landing
---

<div class="gn-home">
<section class="gn-hero" aria-label="The Gym.NET showreel">
<video class="gn-video" autoplay muted loop playsinline controls preload="metadata" poster="images/showreel-poster.jpg">
<source src="../media/gym-net-showreel.mp4" type="video/mp4">
<img src="../media/gym-net-hero.webp" alt="Gym.NET's environments playing in panels over a 16-bit dusk beach">
</video>
</section>
<section class="gn-intro">
<p class="gn-kicker">Reinforcement learning environments for .NET</p>
<h1 class="gn-title">Gym.NET</h1>
<p class="gn-lede">Run Farama Gymnasium tasks in C#. Our tests replay the same seeds and actions in Gym.NET and Gymnasium 1.4.0, then compare observations, rewards, flags, info and rendered frames. See <a href="../architecture.md#how-parity-is-tested">what matches exactly</a> and where hardware and MuJoCo rendering can affect results.</p>
<div class="gn-actions">
<a class="gn-button gn-button-primary" href="../guides/getting_started.md">Get started</a>
<a class="gn-button" href="#select-your-environment">Environments</a>
<a class="gn-button" href="../performance.md">Performance</a>
<a class="gn-button" href="api/index.md">API reference</a>
<a class="gn-button" href="https://github.com/SciSharp/Gym.NET">GitHub</a>
</div>
<div class="gn-code">
<!-- The quick start in C# and in Gymnasium (DR-141): DocFX's own tab-group markup, which its script wires at load like
     any markdown tab group (the look, the keys, and ?tabs=python in the URL opening it on Python). -->
<div class="tabGroup" id="tabgroup_hero">
<ul role="tablist">
<li role="presentation"><a href="#tabpanel_hero_csharp" role="tab" aria-controls="tabpanel_hero_csharp" data-tab="csharp" tabindex="0" aria-selected="true">C#</a></li>
<li role="presentation"><a href="#tabpanel_hero_python" role="tab" aria-controls="tabpanel_hero_python" data-tab="python" tabindex="-1">Python (Gymnasium)</a></li>
</ul>
<section id="tabpanel_hero_csharp" role="tabpanel" data-tab="csharp">
<pre><code class="lang-bash">dotnet add package Gym.NET.Environments --version 1.0.1</code></pre>
<pre><code class="lang-csharp">using Gym;
using Gym.Envs;
using NumSharp;
// make builds the registered env inside Gymnasium's wrappers, as gymnasium.make does
using Env&lt;NDArray, NDArray&gt; env = Gymnasium.Make&lt;NDArray, NDArray&gt;("LunarLander-v3");
(NDArray observation, Info info) = env.Reset(seed: 42);
env.ActionSpace.Seed(42);
using NDArray action = env.ActionSpace.Sample();
observation.Dispose();
(observation, double reward, bool terminated, bool truncated, info)
    = env.Step(action);
observation.Dispose();</code></pre>
</section>
<section id="tabpanel_hero_python" role="tabpanel" data-tab="python" aria-hidden="true" hidden="hidden">
<pre><code class="lang-bash">pip install "gymnasium[box2d]==1.4.0"</code></pre>
<pre><code class="lang-python">import gymnasium as gym
# make builds the registered env inside its wrappers
env = gym.make("LunarLander-v3")
observation, info = env.reset(seed=42)
env.action_space.seed(42)
action = env.action_space.sample()
observation, reward, terminated, truncated, info = env.step(action)
env.close()</code></pre>
</section>
</div>
</div>
</section>

[!INCLUDE [The environment gallery](includes/arcade.md)]

<section class="gn-docmap" aria-label="Documentation">
<a class="gn-card" href="../guides/getting_started.md"><span>Start here</span><strong>Getting started</strong><p>Making envs, the reset/step loop, seeding, spaces, render modes, wrappers, vector envs.</p></a>
<a class="gn-card" href="../guides/creating_custom_environments.md"><span>Build</span><strong>Custom environments</strong><p>Writing an <code>Env&lt;TObs, TAct&gt;</code>, registering it for <code>Gymnasium.Make</code>, checking it.</p></a>
<a class="gn-card" href="../guides/migrating_to_1.0.md"><span>Upgrade</span><strong>Migrating from 0.2</strong><p>What changed in each 0.2 call, and <code>Gym.Legacy</code> for code that cannot move yet.</p></a>
<a class="gn-card" href="../architecture.md"><span>Design</span><strong>Architecture</strong><p>The packages, the env contract, array ownership, and how we test parity with Gymnasium.</p></a>
<a class="gn-card" href="../releases/RELEASE_1.0.1.md"><span>Release</span><strong>1.0.1 notes</strong><p>JAX environments, wrapper options, performance and fixes in the first 1.0 release on NuGet.</p></a>
<a class="gn-card" href="../guides/development_and_testing.md"><span>Contribute</span><strong>Development and testing</strong><p>Building, the unit suite, and the live parity suite against Gymnasium.</p></a>
</section>
</div>
