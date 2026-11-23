using System;
using System.Collections.Generic;
using System.Linq;
using Gym.Environments.Envs;
using Gym.Environments.Envs.Phys2d;
using Gym.Environments.Envs.Tabular;
using Gym.Envs;
using Gym.Experimental.Functional;
using Gym.Tests.Parity.Interop;
using Gym.Tests.Parity.Oracle;
using Gym.Tests.Parity.Pair;
using Gym.Tests.Parity.Session;
using Gym.Tests.Parity.Tests.Vector;
using Gym.Utils;
using Gym.Vector;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;
using NumSharp.Interop.PythonNet;
using Python.Runtime;

namespace Gym.Tests.Parity.Tests.Envs {
    /// <summary>
    ///     Gym.NET's <see cref="Jax.Vmap"/> against <c>jax.vmap</c> on Gymnasium's four JAX functional envs, JAX 0.12.1
    ///     (DR-134…DR-137): each env transformed with <c>jax.jit</c> then <c>jax.vmap</c> on both sides, as the vector envs
    ///     transform theirs, and every function called on the same batches: CartPole at the batch sizes around XLA's remainder
    ///     rules (the defaults compiled in, DR-127, and params, DR-135), Pendulum, the tabular CliffWalking and Blackjack
    ///     stepped through 30 batched steps, two leading axes (DR-137), the errors (DR-136), and the vector envs'
    ///     <c>func_env</c> on the env's own batches, a function replaced on it changing the env's steps.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     Params cross as Gymnasium takes them under vmap, per-env params of equal values (<c>jax.tree.map(lambda x:
    ///     jnp.full(shape, x), params)</c>); Gym.NET's batched functions take one params value for every row (DR-135), which
    ///     <see cref="GymNet_VmapErrors_MatchGymnasium"/> pins against Gymnasium's refusal of a params instance.
    ///     </para>
    ///     <para>
    ///     The phys2d cells need a CPU like the reference one (FMA and AVX2, no AVX-512): XLA vectorizes the batch for the
    ///     host's vector width (DR-127). Elsewhere they are Inconclusive.
    ///     </para>
    ///     Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/functional_jax_env.py#L103">gymnasium/envs/functional_jax_env.py</see>.
    /// </remarks>
    [TestClass]
    public sealed class JaxVmapLiveParityTests : ParityTestBase {
        /// <summary>Gymnasium's per-env params of equal values: every field of <c>params</c> as an array of <c>shape</c>.</summary>
        private const string PerEnvParamsStatements =
            "import jax\n" +
            "import jax.numpy as jnp\n" +
            "result = jax.tree.map(lambda x: jnp.full(shape, x), params)\n";

        /// <summary>Steps a vector env and returns the step with its float32 rewards widened to float64 (Gym.NET's rewards are float64, DR-08).</summary>
        private const string StepFloat64RewardsStatements =
            "import numpy as np\n" +
            "o, r, te, tr, i = env.step(actions)\n" +
            "result = (o, np.asarray(r, dtype=np.float64), te, tr, i)\n";

        /// <summary>A zero reward per env, assigned over the vector env's <c>func_env.reward</c>.</summary>
        private const string ZeroRewardStatements =
            "import jax.numpy as jnp\n" +
            "f.reward = lambda state, action, next_state, rng=None, params=None: jnp.zeros(state.shape[0], dtype=jnp.float32)\n" +
            "result = None\n";

        /// <summary>
        ///     Blackjack's <c>reward</c> with params, row by row through the un-jitted functional env (which applies them, where
        ///     the jitted and vmapped one refuses them), stacked as the batch.
        /// </summary>
        private const string BlackjackRowRewardsStatements =
            "import jax\n" +
            "import jax.numpy as jnp\n" +
            "rows = [f.reward(jax.tree.map(lambda x: x[i], s), a[i], jax.tree.map(lambda x: x[i], ns), k[i], params) for i in range(a.shape[0])]\n" +
            "result = jnp.stack(rows)\n";

        /// <summary>CartPole's params: the defaults compiled in (none passed), then params traced, as the functional cell's sets.</summary>
        private static readonly (string Text, Dictionary<string, object?>? Kwargs)[] CartPoleParamSets = {
            ("compiled defaults", null), ("CartPoleParams()", new Dictionary<string, object?>()),
            ("gravity=9.0, masspole=0.2, total_mass=1.2, length=0.6, polemass_length=0.12", new Dictionary<string, object?> {
                ["gravity"] = 9.0, ["masspole"] = 0.2, ["total_mass"] = 1.2, ["length"] = 0.6, ["polemass_length"] = 0.12,
            }),
            ("force_mag=5.0, tau=0.05, x_init=0.2", new Dictionary<string, object?> { ["force_mag"] = 5.0, ["tau"] = 0.05, ["x_init"] = 0.2 }),
            ("sutton_barto_reward=True, x_threshold=1.0, theta_threshold_radians=0.1",
                new Dictionary<string, object?> { ["sutton_barto_reward"] = true, ["x_threshold"] = 1.0, ["theta_threshold_radians"] = 0.1 }),
        };

        /// <summary>Pendulum's params: the defaults compiled in (none passed), then params traced, as the functional cell's sets.</summary>
        private static readonly (string Text, Dictionary<string, object?>? Kwargs)[] PendulumParamSets = {
            ("compiled defaults", null), ("PendulumParams()", new Dictionary<string, object?>()),
            ("g=9.81", new Dictionary<string, object?> { ["g"] = 9.81 }),
            ("m=2.0, l=0.5, dt=0.1, max_speed=4.0", new Dictionary<string, object?> { ["m"] = 2.0, ["l"] = 0.5, ["dt"] = 0.1, ["max_speed"] = 4.0 }),
            ("high_x=1.0, high_y=0.5", new Dictionary<string, object?> { ["high_x"] = 1.0, ["high_y"] = 0.5 }),
        };

        /// <summary>
        ///     CartPole's five functions vmapped, at batch sizes around both of XLA's remainder rules (with the defaults: 1 is the
        ///     single program, 9 to 15 have no remainder value, the others the last cart's <c>theta_dot</c>, DR-127; with params:
        ///     8 has every cart's, 9 to 16 and multiples of 8 none, DR-135): for each params set, 6 batches of random keys
        ///     (<c>initial</c>) and of random states and pushes, the angles spread to 1e30 (<c>transition</c>, then
        ///     <c>observation</c>, <c>reward</c> and <c>terminal</c> of its result, and both infos), every result whole.
        /// </summary>
        /// <param name="n">The batch size.</param>
        [TestMethod]
        [DataRow(1)]
        [DataRow(2)]
        [DataRow(3)]
        [DataRow(5)]
        [DataRow(7)]
        [DataRow(8)]
        [DataRow(9)]
        [DataRow(12)]
        [DataRow(15)]
        [DataRow(16)]
        [DataRow(17)]
        [DataRow(20)]
        [DataRow(24)]
        [DataRow(31)]
        [DataRow(32)]
        [DataRow(33)]
        [DataRow(64)]
        [DataRow(65)]
        public void GymNet_VmappedCartPole_MatchesGymnasium(int n) {
            SkipOffXlaVectorReferenceCpu("the vmapped CartPole functions");
            using PyRef python = Transformed(Python.gymnasium.envs.phys2d.cartpole.CartPoleFunctional, vmaps: 1);
            var dotnet = new CartPoleFunctional();
            dotnet.Transform(Jax.Jit);
            dotnet.Transform(Jax.Vmap);
            var random = new Random(1000 + n);
            foreach ((string text, Dictionary<string, object?>? kwargs) in CartPoleParamSets) {
                using PyRef pythonParams = kwargs is null ? PyRef.Of(() => PyConvert.ToPython(null)) : PerEnvParams(() => Python.gymnasium.envs.phys2d.cartpole.CartPoleParams(kwargs), n);
                CartPoleParams? dotnetParams = kwargs is null ? null : dotnet.GetDefaultParams(kwargs);
                for (int b = 0; b < 6; b++) {
                    using NDArray keys = RandomKeys(random, n);
                    using NDArray states = RandomRows(random, n, CartPoleRow, b);
                    using NDArray pushes = np.array(Enumerable.Range(0, n).Select(_ => (long)random.Next(2)).ToArray());
                    AssertPhys2dFunctionsSame($"{text}, {n} carts, batch #{b}", python.Object, pythonParams, dotnet, dotnetParams, states, pushes, keys);
                }
            }
        }

        /// <summary>
        ///     Every batch size from 1 to 140 and 14 larger ones up to 1,025, both phys2d envs, with the defaults compiled in and
        ///     with two params sets: the vmapped <c>initial</c> of random keys and <c>transition</c> of random states, 3 batches
        ///     per size (1 above 140), whole. The size rules (DR-127's remainder, DR-135's remainder with params and its unfused
        ///     <c>initial</c> rows) were read from part of these sizes; this cell holds them to all of them, listing every size
        ///     that differs before it fails.
        /// </summary>
        [TestMethod]
        public void GymNet_VmappedSizes_MatchGymnasium() {
            SkipOffXlaVectorReferenceCpu("the vmapped phys2d functions");
            int[] sizes = Enumerable.Range(1, 140).Concat(new[] { 160, 192, 200, 255, 256, 257, 500, 511, 512, 513, 1000, 1023, 1024, 1025 }).ToArray();
            var failures = new List<string>();
            using PyRef cartPole = Transformed(Python.gymnasium.envs.phys2d.cartpole.CartPoleFunctional, vmaps: 1);
            var dotnetCartPole = new CartPoleFunctional();
            dotnetCartPole.Transform(Jax.Jit);
            dotnetCartPole.Transform(Jax.Vmap);
            using PyRef pendulum = Transformed(Python.gymnasium.envs.phys2d.pendulum.PendulumFunctional, vmaps: 1);
            var dotnetPendulum = new PendulumFunctional();
            dotnetPendulum.Transform(Jax.Jit);
            dotnetPendulum.Transform(Jax.Vmap);
            var random = new Random(7000);
            foreach (int n in sizes) {
                int batches = n <= 140 ? 3 : 1;
                foreach ((string text, Dictionary<string, object?>? kwargs) in new[] { CartPoleParamSets[0], CartPoleParamSets[1], CartPoleParamSets[3] }) {
                    using PyRef pythonParams = kwargs is null ? PyRef.Of(() => PyConvert.ToPython(null)) : PerEnvParams(() => Python.gymnasium.envs.phys2d.cartpole.CartPoleParams(kwargs), n);
                    CartPoleParams? dotnetParams = kwargs is null ? null : dotnetCartPole.GetDefaultParams(kwargs);
                    for (int b = 0; b < batches; b++) {
                        using NDArray keys = RandomKeys(random, n);
                        using NDArray states = RandomRows(random, n, CartPoleRow, 1);
                        using NDArray pushes = np.array(Enumerable.Range(0, n).Select(_ => (long)random.Next(2)).ToArray());
                        Collect(failures, $"CartPole {text}, {n} carts, batch #{b}: initial", () => {
                            using PyObject k = keys.ToNumpyCopy();
                            return Python.gymnasium.envs.phys2d.FuncEnv.initial(cartPole.Object, k, Params(pythonParams));
                        }, () => dotnetCartPole.Initial(keys, dotnetParams));
                        Collect(failures, $"CartPole {text}, {n} carts, batch #{b}: transition", () => {
                            using PyObject s = states.ToNumpyCopy();
                            using PyObject a = pushes.ToNumpyCopy();
                            using PyObject k = keys.ToNumpyCopy();
                            return Python.gymnasium.envs.phys2d.FuncEnv.transition(cartPole.Object, s, a, k, Params(pythonParams));
                        }, () => dotnetCartPole.Transition(states, pushes, keys, dotnetParams));
                    }
                }

                foreach ((string text, Dictionary<string, object?>? kwargs) in new[] { PendulumParamSets[0], PendulumParamSets[3] }) {
                    using PyRef pythonParams = kwargs is null ? PyRef.Of(() => PyConvert.ToPython(null)) : PerEnvParams(() => Python.gymnasium.envs.phys2d.pendulum.PendulumParams(kwargs), n);
                    PendulumParams? dotnetParams = kwargs is null ? null : dotnetPendulum.GetDefaultParams(kwargs);
                    for (int b = 0; b < batches; b++) {
                        using NDArray keys = RandomKeys(random, n);
                        using NDArray states = RandomRows(random, n, PendulumRow, 1);
                        using NDArray torques = Torques(random, n);
                        Collect(failures, $"Pendulum {text}, {n} pendulums, batch #{b}: initial", () => {
                            using PyObject k = keys.ToNumpyCopy();
                            return Python.gymnasium.envs.phys2d.FuncEnv.initial(pendulum.Object, k, Params(pythonParams));
                        }, () => dotnetPendulum.Initial(keys, dotnetParams));
                        Collect(failures, $"Pendulum {text}, {n} pendulums, batch #{b}: transition", () => {
                            using PyObject s = states.ToNumpyCopy();
                            using PyObject a = torques.ToNumpyCopy();
                            using PyObject k = keys.ToNumpyCopy();
                            return Python.gymnasium.envs.phys2d.FuncEnv.transition(pendulum.Object, s, a, k, Params(pythonParams));
                        }, () => dotnetPendulum.Transition(states, torques, keys, dotnetParams));
                        Collect(failures, $"Pendulum {text}, {n} pendulums, batch #{b}: reward", () => {
                            using PyObject s = states.ToNumpyCopy();
                            using PyObject a = torques.ToNumpyCopy();
                            using PyObject k = keys.ToNumpyCopy();
                            return Python.gymnasium.envs.phys2d.FuncEnv.reward(pendulum.Object, s, a, s, k, Params(pythonParams));
                        }, () => dotnetPendulum.Reward(states, torques, states, keys, dotnetParams));
                    }
                }
            }

            Assert.AreEqual(0, failures.Count, $"{failures.Count} batches differ:\n{string.Join("\n", failures)}");
        }

        /// <summary>
        ///     Pendulum's five functions vmapped (row by row in Gym.NET, which is XLA's vmapped program for Pendulum, measured):
        ///     for each params set, 6 batches of random keys and of random states and torques (beyond the clip too), the angles
        ///     spread to 1e30, every result whole.
        /// </summary>
        /// <param name="n">The batch size.</param>
        [TestMethod]
        [DataRow(1)]
        [DataRow(2)]
        [DataRow(3)]
        [DataRow(8)]
        [DataRow(13)]
        [DataRow(33)]
        public void GymNet_VmappedPendulum_MatchesGymnasium(int n) {
            SkipOffXlaVectorReferenceCpu("the vmapped Pendulum functions");
            using PyRef python = Transformed(Python.gymnasium.envs.phys2d.pendulum.PendulumFunctional, vmaps: 1);
            var dotnet = new PendulumFunctional();
            dotnet.Transform(Jax.Jit);
            dotnet.Transform(Jax.Vmap);
            var random = new Random(2000 + n);
            foreach ((string text, Dictionary<string, object?>? kwargs) in PendulumParamSets) {
                using PyRef pythonParams = kwargs is null ? PyRef.Of(() => PyConvert.ToPython(null)) : PerEnvParams(() => Python.gymnasium.envs.phys2d.pendulum.PendulumParams(kwargs), n);
                PendulumParams? dotnetParams = kwargs is null ? null : dotnet.GetDefaultParams(kwargs);
                for (int b = 0; b < 6; b++) {
                    using NDArray keys = RandomKeys(random, n);
                    using NDArray states = RandomRows(random, n, PendulumRow, b);
                    using NDArray torques = Torques(random, n);
                    AssertPhys2dFunctionsSame($"{text}, {n} pendulums, batch #{b}", python.Object, pythonParams, dotnet, dotnetParams, states, torques, keys);
                }
            }
        }

        /// <summary>
        ///     The tabular envs vmapped (row by row in Gym.NET, measured equal): <c>initial</c> from random keys, then 30 batched
        ///     steps of random actions with new keys each, the state record after every <c>transition</c> and the
        ///     <c>observation</c>, <c>reward</c> and <c>terminal</c> of every step, whole.
        /// </summary>
        /// <param name="env"><c>CliffWalking</c> or <c>Blackjack</c>.</param>
        /// <param name="n">The batch size.</param>
        [TestMethod]
        [DataRow("CliffWalking", 1)]
        [DataRow("CliffWalking", 4)]
        [DataRow("CliffWalking", 10)]
        [DataRow("Blackjack", 1)]
        [DataRow("Blackjack", 4)]
        [DataRow("Blackjack", 10)]
        public void GymNet_VmappedTabular_MatchesGymnasium(string env, int n) {
            var random = new Random(3000 + n);
            if (env == "CliffWalking") {
                using PyRef python = Transformed(Python.gymnasium.envs.tabular.cliffwalking.CliffWalkingFunctional, vmaps: 1, tabular: true);
                var dotnet = new CliffWalkingFunctional();
                dotnet.Transform(Jax.Jit);
                dotnet.Transform(Jax.Vmap);
                // CliffWalking's actions are (1,) arrays: a (n, 1) batch of moves 0 to 3.
                StepTabular($"CliffWalking x{n}", python.Object, dotnet, n, random, () => {
                    var moves = new long[n, 1];
                    for (int i = 0; i < n; i++)
                        moves[i, 0] = random.Next(4);
                    return np.array(moves);
                });
            } else {
                using PyRef python = Transformed(Python.gymnasium.envs.tabular.blackjack.BlackjackFunctional, vmaps: 1, tabular: true);
                var dotnet = new BlackjackFunctional();
                dotnet.Transform(Jax.Jit);
                dotnet.Transform(Jax.Vmap);
                StepTabular($"Blackjack x{n}", python.Object, dotnet, n, random, () => np.array(Enumerable.Range(0, n).Select(_ => (long)random.Next(2)).ToArray()));
            }
        }

        /// <summary>
        ///     Two vmaps (DR-137) over <c>(n, m)</c> batches, among them <c>(4, 2)</c> and <c>(5, 4)</c>, where XLA's two-level
        ///     programs differ from row by row: Pendulum's <c>initial</c>, <c>transition</c>, <c>observation</c>,
        ///     <c>terminal</c> and infos with the defaults and with params, CartPole's <c>initial</c> without params,
        ///     <c>observation</c>, <c>reward</c> and <c>terminal</c>, and the tabular envs' five functions, every result whole.
        ///     The three functions Gym.NET refuses twice vmapped are pinned: Gymnasium computes them, Gym.NET raises
        ///     <c>NotImplementedError</c> (CartPole's transition, CartPole's <c>initial</c> with params, Pendulum's reward).
        /// </summary>
        [TestMethod]
        public void GymNet_NestedVmap_MatchesGymnasium() {
            SkipOffXlaVectorReferenceCpu("the twice-vmapped phys2d functions");
            using PyRef pythonPendulum = Transformed(Python.gymnasium.envs.phys2d.pendulum.PendulumFunctional, vmaps: 2);
            var dotnetPendulum = new PendulumFunctional();
            dotnetPendulum.Transform(Jax.Jit);
            dotnetPendulum.Transform(Jax.Vmap);
            dotnetPendulum.Transform(Jax.Vmap);
            using PyRef pythonCartPole = Transformed(Python.gymnasium.envs.phys2d.cartpole.CartPoleFunctional, vmaps: 2);
            var dotnetCartPole = new CartPoleFunctional();
            dotnetCartPole.Transform(Jax.Jit);
            dotnetCartPole.Transform(Jax.Vmap);
            dotnetCartPole.Transform(Jax.Vmap);
            var random = new Random(4000);
            foreach ((int n, int m) in new[] { (2, 3), (3, 5), (4, 2), (5, 4), (1, 6) }) {
                foreach ((string text, Dictionary<string, object?>? kwargs) in new[] { PendulumParamSets[0], PendulumParamSets[2] }) {
                    using PyRef pythonParams = kwargs is null ? PyRef.Of(() => PyConvert.ToPython(null)) : PerEnvParams(() => Python.gymnasium.envs.phys2d.pendulum.PendulumParams(kwargs), n, m);
                    PendulumParams? dotnetParams = kwargs is null ? null : dotnetPendulum.GetDefaultParams(kwargs);
                    string what = $"Pendulum {text}, ({n}, {m})";
                    using NDArray keys = Reshaped(RandomKeys(random, n * m), n, m, 2);
                    using NDArray states = Reshaped(RandomRows(random, n * m, PendulumRow, 1), n, m, 2);
                    using NDArray torques = Reshaped(Torques(random, n * m), n, m, 1);
                    AssertPhys2dResultSame($"{what}: initial", () => {
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.phys2d.FuncEnv.initial(pythonPendulum.Object, k, Params(pythonParams));
                    }, () => dotnetPendulum.Initial(keys, dotnetParams));
                    using PyRef pythonNext = PyRef.Of(() => {
                        using PyObject s = states.ToNumpyCopy();
                        using PyObject a = torques.ToNumpyCopy();
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.phys2d.FuncEnv.transition(pythonPendulum.Object, s, a, k, Params(pythonParams));
                    });
                    using NDArray next = dotnetPendulum.Transition(states, torques, keys, dotnetParams);
                    ByteContract.AssertSame($"{what}: transition", Outcome.Returned(PythonRuntime.Run(() => ValueFacts.FromPython(pythonNext.Object))), Outcome.Returned(ValueFacts.Of(next)));
                    AssertPhys2dResultSame($"{what}: observation", () => {
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.phys2d.FuncEnv.observation(pythonPendulum.Object, pythonNext.Object, k, Params(pythonParams));
                    }, () => dotnetPendulum.Observation(next, keys, dotnetParams));
                    AssertPhys2dResultSame($"{what}: terminal", () => {
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.phys2d.FuncEnv.terminal(pythonPendulum.Object, pythonNext.Object, k, Params(pythonParams));
                    }, () => dotnetPendulum.Terminal(next, keys, dotnetParams));
                    AssertPhys2dResultSame($"{what}: state_info", () => {
                        using PyObject s = states.ToNumpyCopy();
                        return Python.gymnasium.envs.phys2d.FuncEnv.state_info(pythonPendulum.Object, s, Params(pythonParams));
                    }, () => dotnetPendulum.StateInfo(states, dotnetParams));
                    // DR-137: Gymnasium's two-level reward returns; Gym.NET's refuses.
                    AssertRefusedTwice($"{what}: reward", () => {
                        using PyObject s = states.ToNumpyCopy();
                        using PyObject a = torques.ToNumpyCopy();
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.phys2d.FuncEnv.reward(pythonPendulum.Object, s, a, pythonNext.Object, k, Params(pythonParams));
                    }, () => dotnetPendulum.Reward(states, torques, next, keys, dotnetParams));
                }

                foreach ((string text, Dictionary<string, object?>? kwargs) in new[] { CartPoleParamSets[0], CartPoleParamSets[3] }) {
                    using PyRef pythonParams = kwargs is null ? PyRef.Of(() => PyConvert.ToPython(null)) : PerEnvParams(() => Python.gymnasium.envs.phys2d.cartpole.CartPoleParams(kwargs), n, m);
                    CartPoleParams? dotnetParams = kwargs is null ? null : dotnetCartPole.GetDefaultParams(kwargs);
                    string what = $"CartPole {text}, ({n}, {m})";
                    using NDArray keys = Reshaped(RandomKeys(random, n * m), n, m, 2);
                    using NDArray states = Reshaped(RandomRows(random, n * m, CartPoleRow, 1), n, m, 4);
                    using NDArray pushes = Reshaped(np.array(Enumerable.Range(0, n * m).Select(_ => (long)random.Next(2)).ToArray()), n, m);
                    Func<PyObject> pythonInitial = () => {
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.phys2d.FuncEnv.initial(pythonCartPole.Object, k, Params(pythonParams));
                    };
                    // DR-137: with params, Gymnasium's two-level initial returns; Gym.NET's refuses (it runs unfused at some shapes).
                    if (kwargs is null)
                        AssertPhys2dResultSame($"{what}: initial", pythonInitial, () => dotnetCartPole.Initial(keys, dotnetParams));
                    else
                        AssertRefusedTwice($"{what}: initial", pythonInitial, () => dotnetCartPole.Initial(keys, dotnetParams));
                    AssertPhys2dResultSame($"{what}: observation", () => {
                        using PyObject s = states.ToNumpyCopy();
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.phys2d.FuncEnv.observation(pythonCartPole.Object, s, k, Params(pythonParams));
                    }, () => dotnetCartPole.Observation(states, keys, dotnetParams));
                    AssertPhys2dResultSame($"{what}: reward", () => {
                        using PyObject s = states.ToNumpyCopy();
                        using PyObject a = pushes.ToNumpyCopy();
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.phys2d.FuncEnv.reward(pythonCartPole.Object, s, a, s, k, Params(pythonParams));
                    }, () => dotnetCartPole.Reward(states, pushes, states, keys, dotnetParams));
                    AssertPhys2dResultSame($"{what}: terminal", () => {
                        using PyObject s = states.ToNumpyCopy();
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.phys2d.FuncEnv.terminal(pythonCartPole.Object, s, k, Params(pythonParams));
                    }, () => dotnetCartPole.Terminal(states, keys, dotnetParams));

                    // DR-137: Gymnasium's two-level transition returns; Gym.NET's refuses.
                    AssertRefusedTwice($"{what}: transition", () => {
                        using PyObject s = states.ToNumpyCopy();
                        using PyObject a = pushes.ToNumpyCopy();
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.phys2d.FuncEnv.transition(pythonCartPole.Object, s, a, k, Params(pythonParams));
                    }, () => dotnetCartPole.Transition(states, pushes, keys, dotnetParams));
                }

                using PyRef pythonCliff = Transformed(Python.gymnasium.envs.tabular.cliffwalking.CliffWalkingFunctional, vmaps: 2, tabular: true);
                var dotnetCliff = new CliffWalkingFunctional();
                dotnetCliff.Transform(Jax.Vmap);
                dotnetCliff.Transform(Jax.Vmap);
                StepTabular($"CliffWalking ({n}, {m})", pythonCliff.Object, dotnetCliff, n, random, () => Reshaped(np.array(Enumerable.Range(0, n * m).Select(_ => (long)random.Next(4)).ToArray()), n, m, 1), m, steps: 6);
                using PyRef pythonBlackjack = Transformed(Python.gymnasium.envs.tabular.blackjack.BlackjackFunctional, vmaps: 2, tabular: true);
                var dotnetBlackjack = new BlackjackFunctional();
                dotnetBlackjack.Transform(Jax.Vmap);
                dotnetBlackjack.Transform(Jax.Vmap);
                StepTabular($"Blackjack ({n}, {m})", pythonBlackjack.Object, dotnetBlackjack, n, random, () => Reshaped(np.array(Enumerable.Range(0, n * m).Select(_ => (long)random.Next(2)).ToArray()), n, m), m, steps: 6);
            }
        }

        /// <summary>
        ///     The errors: vmap's own (arguments of different leading sizes, a 0-d argument, no array at all, keys that are no
        ///     keys) as Gymnasium's types with Gym.NET's texts (DR-136); the single functions' own errors on a batch of bad rows
        ///     (CartPole's <c>None</c> and dimensioned pushes, Pendulum's 0-d, empty, <c>None</c> and complex torques,
        ///     CliffWalking's 0-d moves) whole, type and text; a params instance, which Gymnasium refuses and Gym.NET applies to
        ///     every row, equal to Gymnasium's per-env params of equal values (DR-135); and Blackjack's <c>reward</c> with params,
        ///     which Gymnasium's jitted and vmapped function refuses (<c>TracerBoolConversionError</c>) and Gym.NET applies as the
        ///     un-jitted function does, row by row (DR-123).
        /// </summary>
        [TestMethod]
        public void GymNet_VmapErrors_MatchGymnasium() {
            SkipOffXlaVectorReferenceCpu("the vmapped phys2d functions");
            using PyRef cartPole = Transformed(Python.gymnasium.envs.phys2d.cartpole.CartPoleFunctional, vmaps: 1);
            var dotnetCartPole = new CartPoleFunctional();
            dotnetCartPole.Transform(Jax.Jit);
            dotnetCartPole.Transform(Jax.Vmap);
            using PyRef pendulum = Transformed(Python.gymnasium.envs.phys2d.pendulum.PendulumFunctional, vmaps: 1);
            var dotnetPendulum = new PendulumFunctional();
            dotnetPendulum.Transform(Jax.Jit);
            dotnetPendulum.Transform(Jax.Vmap);
            var random = new Random(5000);
            using NDArray keys = RandomKeys(random, 4);
            using NDArray carts = RandomRows(random, 4, CartPoleRow, 1);
            using NDArray pendulums = RandomRows(random, 4, PendulumRow, 1);

            // vmap's own errors: Gymnasium's types, Gym.NET's texts (DR-136).
            using (NDArray three = np.array(new long[] { 1, 0, 1 }))
                AssertSameErrorType("transition, 3 pushes for 4 carts", () => CartPoleTransition(cartPole, carts, three, keys), () => dotnetCartPole.Transition(carts, three, keys));
            using (NDArray zeroD = NDArray.Scalar(1L))
                AssertSameErrorType("transition, a 0-d push", () => CartPoleTransition(cartPole, carts, zeroD, keys), () => dotnetCartPole.Transition(carts, zeroD, keys));
            AssertSameErrorType("observation(None, None)", () => {
                using PyObject none = PyConvert.ToPython(null);
                return Python.gymnasium.envs.phys2d.FuncEnv.observation(cartPole.Object, none, none);
            }, () => dotnetCartPole.Observation(null!, null));
            AssertSameErrorType("initial(None)", () => {
                using PyObject none = PyConvert.ToPython(null);
                return Python.gymnasium.envs.phys2d.FuncEnv.initial(cartPole.Object, none);
            }, () => dotnetCartPole.Initial(null));
            using (NDArray single = np.array(new uint[] { 3, 4 }))
                AssertSameErrorType("initial of one key, whose rows are 0-d", () => {
                    using PyObject k = single.ToNumpyCopy();
                    return Python.gymnasium.envs.phys2d.FuncEnv.initial(cartPole.Object, k);
                }, () => dotnetCartPole.Initial(single));
            using (NDArray wide = np.zeros(new Shape(4, 3), np.uint32))
                AssertSameErrorType("initial of (4, 3) keys", () => {
                    using PyObject k = wide.ToNumpyCopy();
                    return Python.gymnasium.envs.phys2d.FuncEnv.initial(cartPole.Object, k);
                }, () => dotnetCartPole.Initial(wide));
            using (NDArray flat = np.zeros(new Shape(4), np.float32))
            using (NDArray pushes = np.array(new long[] { 1, 0, 1, 1 }))
                AssertSameErrorType("transition of a (4,) state, whose rows are 0-d", () => CartPoleTransition(cartPole, flat, pushes, keys), () => dotnetCartPole.Transition(flat, pushes, keys));

            // The single functions' own errors on every row: type and text.
            ByteContract.AssertSame("transition, None pushes", Outcome.CapturePython(() => {
                using PyObject s = carts.ToNumpyCopy();
                using PyObject none = PyConvert.ToPython(null);
                using PyObject k = keys.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.transition(cartPole.Object, s, none, k);
            }), Outcome.Capture(() => dotnetCartPole.Transition(carts, null!, keys)));
            using (NDArray rows = np.ones(new Shape(4, 1), np.int64))
                ByteContract.AssertSame("transition, (4, 1) pushes", Outcome.CapturePython(() => CartPoleTransition(cartPole, carts, rows, keys)),
                    Outcome.Capture(() => dotnetCartPole.Transition(carts, rows, keys)));
            foreach ((string text, Func<NDArray?> make) in new (string, Func<NDArray?>)[] {
                         ("(4,) torques", () => np.array(new[] { 0.5f, 1f, -1f, 2f })), ("(4, 0) torques", () => np.zeros(new Shape(4, 0), np.float32)),
                         ("None torques", () => null), ("complex torques", () => np.zeros(new Shape(4, 1), np.complex128)),
                     }) {
                using NDArray? torques = make();
                ByteContract.AssertSame($"pendulum transition, {text}", Outcome.CapturePython(() => {
                    using PyObject s = pendulums.ToNumpyCopy();
                    using PyObject a = torques is null ? PyConvert.ToPython(null) : torques.ToNumpyCopy();
                    using PyObject k = keys.ToNumpyCopy();
                    return Python.gymnasium.envs.phys2d.FuncEnv.transition(pendulum.Object, s, a, k);
                }), Outcome.Capture(() => dotnetPendulum.Transition(pendulums, torques!, keys)));
            }

            using (PyRef cliff = Transformed(Python.gymnasium.envs.tabular.cliffwalking.CliffWalkingFunctional, vmaps: 1, tabular: true)) {
                var dotnetCliff = new CliffWalkingFunctional();
                dotnetCliff.Transform(Jax.Vmap);
                using CliffWalkingState start = dotnetCliff.Initial(keys);
                using NDArray moves = np.array(new long[] { 0, 1, 2, 3 });
                ByteContract.AssertSame("cliffwalking transition, (4,) moves", Outcome.CapturePython(() => {
                    using PyObject k = keys.ToNumpyCopy();
                    using PyObject s = Python.gymnasium.envs.tabular.FuncEnv.initial(cliff.Object, k);
                    using PyObject a = moves.ToNumpyCopy();
                    return Python.gymnasium.envs.tabular.FuncEnv.transition(cliff.Object, s, a, k);
                }), Outcome.Capture(() => dotnetCliff.Transition(start, moves, keys)));
            }

            // DR-135: one params instance, refused by Gymnasium, applied to every row by Gym.NET as Gymnasium's per-env params.
            var kwargs = new Dictionary<string, object?> { ["force_mag"] = 5.0, ["tau"] = 0.05 };
            using (NDArray pushes = np.array(new long[] { 1, 0, 0, 1 })) {
                Outcome refused = Outcome.CapturePython(() => {
                    using PyObject s = carts.ToNumpyCopy();
                    using PyObject a = pushes.ToNumpyCopy();
                    using PyObject k = keys.ToNumpyCopy();
                    using PyObject p = Python.gymnasium.envs.phys2d.cartpole.CartPoleParams(kwargs);
                    return Python.gymnasium.envs.phys2d.FuncEnv.transition(cartPole.Object, s, a, k, p);
                });
                Assert.AreEqual("ValueError", refused.Raised?.Type, $"Gymnasium's vmap refuses a params instance: {refused}");
                using PyRef perEnv = PerEnvParams(() => Python.gymnasium.envs.phys2d.cartpole.CartPoleParams(kwargs), 4);
                ByteContract.AssertSame("transition with one params value for every cart (DR-135)", Outcome.CapturePython(() => {
                    using PyObject s = carts.ToNumpyCopy();
                    using PyObject a = pushes.ToNumpyCopy();
                    using PyObject k = keys.ToNumpyCopy();
                    return Python.gymnasium.envs.phys2d.FuncEnv.transition(cartPole.Object, s, a, k, perEnv.Object);
                }), Outcome.Capture(() => dotnetCartPole.Transition(carts, pushes, keys, dotnetCartPole.GetDefaultParams(kwargs))));
            }

            // Blackjack's reward with params: Gymnasium's jitted and vmapped reward refuses them; Gym.NET applies them per row.
            using PyRef blackjack = Transformed(Python.gymnasium.envs.tabular.blackjack.BlackjackFunctional, vmaps: 1, tabular: true);
            using PyRef plainBlackjack = PyRef.Of(Python.gymnasium.envs.tabular.blackjack.BlackjackFunctional);
            var dotnetBlackjack = new BlackjackFunctional();
            dotnetBlackjack.Transform(Jax.Vmap);
            using BlackjackState hands = dotnetBlackjack.Initial(keys);
            using NDArray sticks = np.zeros(new Shape(4), np.int64);
            using BlackjackState dealt = dotnetBlackjack.Transition(hands, sticks, keys);
            var natural = new Dictionary<string, object?> { ["natural"] = true };
            Outcome traced = Outcome.CapturePython(() => {
                using PyObject k = keys.ToNumpyCopy();
                using PyObject s = Python.gymnasium.envs.tabular.FuncEnv.initial(blackjack.Object, k);
                using PyObject a = sticks.ToNumpyCopy();
                using PyObject ns = Python.gymnasium.envs.tabular.FuncEnv.transition(blackjack.Object, s, a, k);
                using PyRef perEnv = PerEnvParams(() => BlackJackParams(natural), 4);
                using PyObject function = blackjack.Object.GetAttr("reward");
                return function.Invoke(s, a, ns, k, perEnv.Object);
            });
            Assert.AreEqual("jax.errors.TracerBoolConversionError", traced.Raised?.Type, $"Gymnasium's vmapped reward refuses traced params: {traced}");
            ByteContract.AssertSame("blackjack reward with natural=True, row by row (DR-123, DR-135)", Outcome.CapturePython(() => {
                using PyObject k = keys.ToNumpyCopy();
                using PyObject s = Python.gymnasium.envs.tabular.FuncEnv.initial(blackjack.Object, k);
                using PyObject a = sticks.ToNumpyCopy();
                using PyObject ns = Python.gymnasium.envs.tabular.FuncEnv.transition(blackjack.Object, s, a, k);
                using PyObject p = BlackJackParams(natural);
                return Python.evalStmts(BlackjackRowRewardsStatements, "result", ("f", plainBlackjack.Object), ("s", s), ("a", a), ("ns", ns), ("k", k), ("params", p));
            }), Outcome.Capture(() => dotnetBlackjack.Reward(hands, sticks, dealt, keys, dotnetBlackjack.GetDefaultParams(natural))));
        }

        /// <summary>
        ///     The vector envs' <c>func_env</c> is vmapped as Gymnasium's is (DR-134): after a seeded reset of 5 envs, its
        ///     functions called on the env's own state (<c>observation</c> with and without keys, <c>transition</c>,
        ///     <c>reward</c>, <c>terminal</c>, <c>state_info</c>, <c>step_info</c>), every result whole; then a zero reward
        ///     assigned over <c>func_env.reward</c> on both sides, and the env's next steps pay it.
        /// </summary>
        /// <param name="id">The id.</param>
        [TestMethod]
        [DataRow("phys2d/CartPole-v1")]
        [DataRow("phys2d/Pendulum-v0")]
        public void GymNet_VectorEnvFuncEnv_MatchesGymnasium(string id) {
            SkipOffXlaVectorReferenceCpu("the vmapped phys2d functions");
            bool cartPole = id.Contains("CartPole", StringComparison.Ordinal);
            using PyRef python = PyRef.Of(() => Python.gymnasium.make_vec(id, 5));
            using IVectorEnv dotnet = Gymnasium.MakeVec(id, numEnvs: 5);
            using PyRef pythonFuncEnv = PyRef.Of(() => Python.gymnasium.envs.phys2d.FunctionalJaxVectorEnv.func_env(python.Object));
            ByteContract.AssertSame("reset(seed=3)", Outcome.CapturePython(() => Python.gymnasium.Env.reset(python.Object, 3)),
                Outcome.Capture(() => VectorEnvLiveParityTests.ResetTuple(dotnet.Reset(3))));
            var random = new Random(6000);
            using NDArray keys = RandomKeys(random, 5);
            using NDArray actions = cartPole ? np.array(new long[] { 1, 0, 1, 1, 0 }) : Torques(random, 5);
            using NDArray state = (NDArray)PyAttributes.GetAttr(dotnet, "state")!;
            using PyRef pythonState = PyRef.Of(() => Python.builtins.getattr(python.Object, "state"));
            using PyRef none = PyRef.Of(() => PyConvert.ToPython(null));
            if (cartPole) {
                var funcEnv = ((CartPoleJaxVectorEnv)dotnet).FuncEnv;
                AssertVectorFuncEnvSame(pythonFuncEnv.Object, pythonState.Object, none.Object, funcEnv, state, actions, keys);
                funcEnv.Reward = (s, a, ns, rng, p) => np.zeros(new Shape(s.shape[0]), np.float32);
            } else {
                var funcEnv = ((PendulumJaxVectorEnv)dotnet).FuncEnv;
                AssertVectorFuncEnvSame(pythonFuncEnv.Object, pythonState.Object, none.Object, funcEnv, state, actions, keys);
                funcEnv.Reward = (s, a, ns, rng, p) => np.zeros(new Shape(s.shape[0]), np.float32);
            }

            Outcome.CapturePython(() => Python.evalStmts(ZeroRewardStatements, "result", ("f", pythonFuncEnv.Object))).Expect("func_env.reward = zeros");
            for (int i = 1; i <= 3; i++) {
                ByteContract.AssertSame($"step #{i} with the zero reward", Outcome.CapturePython(() => {
                    using PyObject value = actions.ToNumpyCopy();
                    return Python.evalStmts(StepFloat64RewardsStatements, "result", ("env", python.Object), ("actions", value));
                }), Outcome.Capture(() => VectorEnvLiveParityTests.StepTuple(dotnet.Step(actions))));
            }
        }

        /// <summary>The functions of a vector env's <c>func_env</c> on its own batch, compared on both sides.</summary>
        /// <typeparam name="TRender">The env's render state type.</typeparam>
        /// <typeparam name="TParams">The env's params type.</typeparam>
        /// <param name="python">Gymnasium's <c>func_env</c>.</param>
        /// <param name="pythonState">Gymnasium's vector env's state.</param>
        /// <param name="none">Python's <c>None</c>.</param>
        /// <param name="dotnet">Gym.NET's <c>FuncEnv</c>.</param>
        /// <param name="state">Gym.NET's vector env's state (equal to Gymnasium's after the compared reset).</param>
        /// <param name="actions">The actions.</param>
        /// <param name="keys">The keys.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        private static void AssertVectorFuncEnvSame<TRender, TParams>(PyObject python, PyObject pythonState, PyObject none,
            FuncEnv<NDArray, NDArray, NDArray, NDArray, NDArray, TRender, TParams> dotnet, NDArray state, NDArray actions, NDArray keys) where TParams : class {
            ByteContract.AssertSame("func_env.observation(state, None)", Outcome.CapturePython(() => Python.gymnasium.envs.phys2d.FuncEnv.observation(python, pythonState, none)),
                Outcome.Capture(() => dotnet.Observation(state, null)));
            using PyRef pythonNext = PyRef.Of(() => {
                using PyObject a = actions.ToNumpyCopy();
                using PyObject k = keys.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.transition(python, pythonState, a, k);
            });
            using NDArray next = dotnet.Transition(state, actions, keys);
            ValueFacts pythonNextFacts = PythonRuntime.Run(() => ValueFacts.FromPython(pythonNext.Object));
            ByteContract.AssertSame("func_env.transition", Outcome.Returned(pythonNextFacts), Outcome.Returned(ValueFacts.Of(next)));
            ByteContract.AssertSame("func_env.observation(next, keys)", Outcome.CapturePython(() => {
                using PyObject k = keys.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.observation(python, pythonNext.Object, k);
            }), Outcome.Capture(() => dotnet.Observation(next, keys)));
            ByteContract.AssertSame("func_env.reward", Outcome.CapturePython(() => {
                using PyObject a = actions.ToNumpyCopy();
                using PyObject k = keys.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.reward(python, pythonState, a, pythonNext.Object, k);
            }), Outcome.Capture(() => dotnet.Reward(state, actions, next, keys)));
            ByteContract.AssertSame("func_env.terminal", Outcome.CapturePython(() => {
                using PyObject k = keys.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.terminal(python, pythonNext.Object, k);
            }), Outcome.Capture(() => dotnet.Terminal(next, keys)));
            ByteContract.AssertSame("func_env.state_info", Outcome.CapturePython(() => Python.gymnasium.envs.phys2d.FuncEnv.state_info(python, pythonState)),
                Outcome.Capture(() => dotnet.StateInfo(state)));
            ByteContract.AssertSame("func_env.step_info", Outcome.CapturePython(() => {
                using PyObject a = actions.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.step_info(python, pythonState, a, pythonNext.Object);
            }), Outcome.Capture(() => dotnet.StepInfo(state, actions, next)));
        }

        /// <summary>
        ///     Calls a phys2d env's batched functions on both sides and compares each result whole: <c>initial</c> of the keys,
        ///     <c>transition</c> of the states, then <c>observation</c> and <c>terminal</c> of its result, <c>reward</c> of the
        ///     transition, and <c>state_info</c> and <c>step_info</c>.
        /// </summary>
        /// <typeparam name="TRender">The env's render state type.</typeparam>
        /// <typeparam name="TParams">The env's params type.</typeparam>
        /// <param name="what">The case, for the report.</param>
        /// <param name="python">Gymnasium's transformed functional env.</param>
        /// <param name="pythonParams">Gymnasium's per-env params, or <c>None</c> to leave the keyword out.</param>
        /// <param name="dotnet">Gym.NET's transformed functional env.</param>
        /// <param name="dotnetParams">Gym.NET's params for every row, or <see langword="null"/> for the defaults compiled in.</param>
        /// <param name="states">The batch of float32 states.</param>
        /// <param name="actions">The batch of actions.</param>
        /// <param name="keys">The batch of keys.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        private static void AssertPhys2dFunctionsSame<TRender, TParams>(string what, PyObject python, PyRef pythonParams,
            FuncEnv<NDArray, NDArray, NDArray, NDArray, NDArray, TRender, TParams> dotnet, TParams? dotnetParams, NDArray states, NDArray actions, NDArray keys)
            where TParams : class {
            ByteContract.AssertSame($"{what}: initial", Outcome.CapturePython(() => {
                using PyObject k = keys.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.initial(python, k, Params(pythonParams));
            }), Outcome.Capture(() => dotnet.Initial(keys, dotnetParams)));
            using PyRef pythonNext = PyRef.Of(() => {
                using PyObject s = states.ToNumpyCopy();
                using PyObject a = actions.ToNumpyCopy();
                using PyObject k = keys.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.transition(python, s, a, k, Params(pythonParams));
            });
            using NDArray next = dotnet.Transition(states, actions, keys, dotnetParams);
            // The held state described in place: returning it from CapturePython would release the reference.
            ValueFacts pythonState = PythonRuntime.Run(() => ValueFacts.FromPython(pythonNext.Object));
            ByteContract.AssertSame($"{what}: transition", Outcome.Returned(pythonState), Outcome.Returned(ValueFacts.Of(next)));
            ByteContract.AssertSame($"{what}: observation", Outcome.CapturePython(() => {
                using PyObject k = keys.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.observation(python, pythonNext.Object, k, Params(pythonParams));
            }), Outcome.Capture(() => dotnet.Observation(next, keys, dotnetParams)));
            ByteContract.AssertSame($"{what}: reward", Outcome.CapturePython(() => {
                using PyObject s = states.ToNumpyCopy();
                using PyObject a = actions.ToNumpyCopy();
                using PyObject k = keys.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.reward(python, s, a, pythonNext.Object, k, Params(pythonParams));
            }), Outcome.Capture(() => dotnet.Reward(states, actions, next, keys, dotnetParams)));
            ByteContract.AssertSame($"{what}: terminal", Outcome.CapturePython(() => {
                using PyObject k = keys.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.terminal(python, pythonNext.Object, k, Params(pythonParams));
            }), Outcome.Capture(() => dotnet.Terminal(next, keys, dotnetParams)));
            ByteContract.AssertSame($"{what}: state_info", Outcome.CapturePython(() => {
                using PyObject s = states.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.state_info(python, s, Params(pythonParams));
            }), Outcome.Capture(() => dotnet.StateInfo(states, dotnetParams)));
            ByteContract.AssertSame($"{what}: step_info", Outcome.CapturePython(() => {
                using PyObject s = states.ToNumpyCopy();
                using PyObject a = actions.ToNumpyCopy();
                return Python.gymnasium.envs.phys2d.FuncEnv.step_info(python, s, a, pythonNext.Object, Params(pythonParams));
            }), Outcome.Capture(() => dotnet.StepInfo(states, actions, next, dotnetParams)));
        }

        /// <summary>
        ///     Pins a function Gym.NET refuses twice vmapped (DR-137): Gymnasium's two-level program returns, Gym.NET raises
        ///     <c>NotImplementedError</c>.
        /// </summary>
        /// <param name="what">The call, for the report.</param>
        /// <param name="python">Gymnasium's call; runs under the GIL.</param>
        /// <param name="dotnet">Gym.NET's call.</param>
        /// <exception cref="AssertFailedException">Thrown when Gymnasium raises or Gym.NET does not refuse.</exception>
        private static void AssertRefusedTwice(string what, Func<PyObject> python, Func<object?> dotnet) {
            Outcome pythonOutcome = Outcome.CapturePython(python);
            Outcome dotnetOutcome = Outcome.Capture(dotnet);
            Assert.IsNull(pythonOutcome.Raised, $"{what}: Gymnasium's twice-vmapped function: {pythonOutcome}");
            Assert.AreEqual("NumSharp.NotImplementedError", dotnetOutcome.Raised?.Type, $"{what}: Gym.NET refuses it twice vmapped (DR-137): {dotnetOutcome}");
        }

        /// <summary>Compares one batched result of both sides whole, recording a difference instead of throwing it.</summary>
        /// <param name="failures">Receives the difference's first lines.</param>
        /// <param name="what">The call, for the report.</param>
        /// <param name="python">Gymnasium's call; runs under the GIL.</param>
        /// <param name="dotnet">Gym.NET's call; its result is released after the comparison.</param>
        private static void Collect(List<string> failures, string what, Func<PyObject> python, Func<object?> dotnet) {
            try {
                ByteContract.AssertSame(what, Outcome.CapturePython(python), Outcome.Capture(dotnet));
            } catch (ParityException difference) {
                failures.Add(string.Join(" | ", difference.Message.Split('\n').Take(4).Select(line => line.Trim())));
            }
        }

        /// <summary>Compares one batched result of both sides whole.</summary>
        /// <param name="what">The call, for the report.</param>
        /// <param name="python">Gymnasium's call; runs under the GIL.</param>
        /// <param name="dotnet">Gym.NET's call; its result is released after the comparison.</param>
        /// <exception cref="ParityException">Thrown when the results differ.</exception>
        private static void AssertPhys2dResultSame(string what, Func<PyObject> python, Func<object?> dotnet) =>
            ByteContract.AssertSame(what, Outcome.CapturePython(python), Outcome.Capture(dotnet));

        /// <summary>
        ///     Steps a tabular env's batched functions on both sides: <c>initial</c> of random keys, then each step's
        ///     <c>observation</c>, <c>transition</c> with new keys, <c>reward</c> and <c>terminal</c>, the state record compared
        ///     after every transition and every result whole.
        /// </summary>
        /// <typeparam name="TState">The state record's type.</typeparam>
        /// <typeparam name="TRender">The env's render state type.</typeparam>
        /// <typeparam name="TParams">The env's params type.</typeparam>
        /// <param name="label">What runs, for the reports.</param>
        /// <param name="python">Gymnasium's transformed functional env.</param>
        /// <param name="dotnet">Gym.NET's transformed functional env.</param>
        /// <param name="n">The leading batch size.</param>
        /// <param name="random">The generator of keys and actions.</param>
        /// <param name="actions">Makes a new batch of actions.</param>
        /// <param name="m">The second batch size of a twice-vmapped env, or 0 for one axis.</param>
        /// <param name="steps">How many steps.</param>
        /// <exception cref="ParityException">Thrown at the first difference.</exception>
        private static void StepTabular<TState, TRender, TParams>(string label, PyObject python,
            FuncEnv<TState, NDArray, NDArray, NDArray, NDArray, TRender, TParams> dotnet, int n, Random random, Func<NDArray> actions, int m = 0, int steps = 30)
            where TState : class, IDisposable {
            NDArray NewKeys() => m == 0 ? RandomKeys(random, n) : Reshaped(RandomKeys(random, n * m), n, m, 2);
            NDArray keys = NewKeys();
            PyRef pythonState = PyRef.Of(() => {
                using PyObject k = keys.ToNumpyCopy();
                return Python.gymnasium.envs.tabular.FuncEnv.initial(python, k);
            });
            TState state = dotnet.Initial(keys);
            try {
                ByteContract.AssertSame($"{label}: initial", Outcome.Returned(PythonRuntime.Run(() => ValueFacts.FromPython(pythonState.Object))), Outcome.Returned(ValueFacts.Of(state)));
                for (int step = 1; step <= steps; step++) {
                    ByteContract.AssertSame($"{label}: observation before step {step}", Outcome.CapturePython(() => {
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.tabular.FuncEnv.observation(python, pythonState.Object, k);
                    }), Outcome.Capture(() => dotnet.Observation(state, keys)));
                    keys.Dispose();
                    keys = NewKeys();
                    using NDArray action = actions();
                    PyRef pythonNext = PyRef.Of(() => {
                        using PyObject a = action.ToNumpyCopy();
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.tabular.FuncEnv.transition(python, pythonState.Object, a, k);
                    });
                    TState next = dotnet.Transition(state, action, keys);
                    ByteContract.AssertSame($"{label}: transition {step}", Outcome.Returned(PythonRuntime.Run(() => ValueFacts.FromPython(pythonNext.Object))), Outcome.Returned(ValueFacts.Of(next)));
                    ByteContract.AssertSame($"{label}: reward {step}", Outcome.CapturePython(() => {
                        using PyObject a = action.ToNumpyCopy();
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.tabular.FuncEnv.reward(python, pythonState.Object, a, pythonNext.Object, k);
                    }), Outcome.Capture(() => dotnet.Reward(state, action, next, keys)));
                    ByteContract.AssertSame($"{label}: terminal {step}", Outcome.CapturePython(() => {
                        using PyObject k = keys.ToNumpyCopy();
                        return Python.gymnasium.envs.tabular.FuncEnv.terminal(python, pythonNext.Object, k);
                    }), Outcome.Capture(() => dotnet.Terminal(next, keys)));
                    pythonState.Dispose();
                    pythonState = pythonNext;
                    state.Dispose();
                    state = next;
                }
            } finally {
                pythonState.Dispose();
                state.Dispose();
                keys.Dispose();
            }
        }

        /// <summary>
        ///     Compares a vmap error's type on both sides (DR-136: Gymnasium's types at the same call, Gym.NET's own texts):
        ///     both must raise, Gym.NET the type Gymnasium's maps to.
        /// </summary>
        /// <param name="what">The call, for the report.</param>
        /// <param name="python">Gymnasium's call; runs under the GIL.</param>
        /// <param name="dotnet">Gym.NET's call.</param>
        /// <exception cref="AssertFailedException">Thrown when a side returns, or the types differ.</exception>
        private static void AssertSameErrorType(string what, Func<PyObject> python, Func<object?> dotnet) {
            Outcome pythonOutcome = Outcome.CapturePython(python);
            Outcome dotnetOutcome = Outcome.Capture(dotnet);
            Assert.IsNotNull(pythonOutcome.Raised, $"{what}: Gymnasium returned {pythonOutcome}");
            Assert.IsNotNull(dotnetOutcome.Raised, $"{what}: Gym.NET returned {dotnetOutcome}");
            Assert.AreEqual(ExceptionMap.DotNetTypeFor(pythonOutcome.Raised!.Type), dotnetOutcome.Raised!.Type, $"{what}: python {pythonOutcome.Raised} vs dotnet {dotnetOutcome.Raised}");
        }

        /// <summary>Gymnasium's vmapped CartPole transition of a batch, with the defaults compiled in.</summary>
        /// <param name="env">Gymnasium's transformed functional env.</param>
        /// <param name="states">The states.</param>
        /// <param name="pushes">The pushes.</param>
        /// <param name="keys">The keys.</param>
        /// <returns>A new owned reference to the result. Must run under the GIL.</returns>
        /// <exception cref="PythonException">Thrown when the function raises.</exception>
        private static PyObject CartPoleTransition(PyRef env, NDArray states, NDArray pushes, NDArray keys) {
            using PyObject s = states.ToNumpyCopy();
            using PyObject a = pushes.ToNumpyCopy();
            using PyObject k = keys.ToNumpyCopy();
            return Python.gymnasium.envs.phys2d.FuncEnv.transition(env.Object, s, a, k);
        }

        /// <summary>
        ///     A Gymnasium functional env transformed as the vector envs transform theirs: <c>jax.jit</c>, then <c>jax.vmap</c>
        ///     <paramref name="vmaps"/> times.
        /// </summary>
        /// <param name="create">Builds the env (a facade row).</param>
        /// <param name="vmaps">How many vmaps.</param>
        /// <param name="tabular">Whether the env is a tabular one (its own facade rows).</param>
        /// <returns>The held env.</returns>
        /// <exception cref="PythonException">Thrown when a transform raises.</exception>
        private static PyRef Transformed(Func<PyObject> create, int vmaps, bool tabular = false) => PyRef.Of(() => {
            PyObject env = create();
            try {
                using (PyObject jit = Python.jax.jit())
                    Transform(env, jit, tabular);
                for (int i = 0; i < vmaps; i++) {
                    using PyObject vmap = Python.jax.vmap();
                    Transform(env, vmap, tabular);
                }

                return env;
            } catch {
                // The env never reached the holder: it is this call's to release.
                env.Dispose();
                throw;
            }
        });

        /// <summary>Applies a transformation through the env's family of facade rows.</summary>
        /// <param name="env">The env.</param>
        /// <param name="func">The transformation.</param>
        /// <param name="tabular">Whether the env is a tabular one.</param>
        /// <exception cref="PythonException">Thrown when the transform raises.</exception>
        private static void Transform(PyObject env, PyObject func, bool tabular) {
            if (tabular)
                Python.gymnasium.envs.tabular.FuncEnv.transform(env, func);
            else
                Python.gymnasium.envs.phys2d.FuncEnv.transform(env, func);
        }

        /// <summary>Gymnasium's per-env params of equal values: each field of the params <paramref name="create"/> builds as an array of <paramref name="shape"/>.</summary>
        /// <param name="create">Builds the params instance (a facade row).</param>
        /// <param name="shape">The batch's leading shape.</param>
        /// <returns>The held params.</returns>
        /// <exception cref="PythonException">Thrown when the conversion raises.</exception>
        private static PyRef PerEnvParams(Func<PyObject> create, params int[] shape) => PyRef.Of(() => {
            using PyObject @params = create();
            PyObject[] dims = shape.Select(d => (PyObject)new PyInt(d)).ToArray();
            try {
                using var tuple = new PyTuple(dims);
                return Python.evalStmts(PerEnvParamsStatements, "result", ("params", @params), ("shape", tuple));
            } finally {
                foreach (PyObject dim in dims)
                    dim.Dispose();
            }
        });

        /// <summary><c>BlackJackParams(**kwargs)</c> from the module, for the reward cells.</summary>
        /// <param name="kwargs">The fields in Python spelling.</param>
        /// <returns>A new owned reference. Must run under the GIL.</returns>
        /// <exception cref="PythonException">Thrown for an unknown field.</exception>
        private static PyObject BlackJackParams(IReadOnlyDictionary<string, object?> kwargs) {
            using PyObject type = PythonRuntime.Import("gymnasium.envs.tabular.blackjack").GetAttr("BlackJackParams");
            using PyDict arguments = PyConvert.ToKwargs(kwargs);
            return type.Invoke(Array.Empty<PyObject>(), arguments);
        }

        /// <summary>The params to pass, or <see langword="null"/> to leave the keyword out (a held <c>None</c> stands for that).</summary>
        /// <param name="params">The held params or <c>None</c>.</param>
        /// <returns>The params object, or <see langword="null"/>. Must run under the GIL.</returns>
        private static PyObject? Params(PyRef @params) => @params.Object.IsNone() ? null : @params.Object;

        /// <summary>Random legacy keys: a uint32 <c>(n, 2)</c> array of any words (every pair is a valid key).</summary>
        /// <param name="random">The generator.</param>
        /// <param name="n">How many keys.</param>
        /// <returns>The keys, a new array.</returns>
        private static NDArray RandomKeys(Random random, int n) {
            var words = new uint[n, 2];
            for (int i = 0; i < n; i++) {
                words[i, 0] = (uint)random.NextInt64(0, 1L << 32);
                words[i, 1] = (uint)random.NextInt64(0, 1L << 32);
            }

            return np.array(words);
        }

        /// <summary>A float32 batch of <paramref name="n"/> states, each row from <paramref name="row"/>.</summary>
        /// <param name="random">The generator.</param>
        /// <param name="n">How many rows.</param>
        /// <param name="row">Makes one row from the generator and its index.</param>
        /// <param name="batch">The batch's index: the first batch starts at the edge rows.</param>
        /// <returns>The states, a new <c>(n, width)</c> array.</returns>
        private static NDArray RandomRows(Random random, int n, Func<Random, int, float[]> row, int batch) {
            float[][] rows = Enumerable.Range(0, n).Select(i => row(random, batch == 0 ? i : 1000 + i)).ToArray();
            var values = new float[n, rows.Length == 0 ? 0 : rows[0].Length];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < rows[i].Length; j++)
                    values[i, j] = rows[i][j];
            return np.array(values);
        }

        /// <summary>
        ///     One CartPole state: the edges first (zero, the thresholds, subnormals, a quarter turn, huge values), then random
        ///     positions and speeds with angles spread log-uniformly from 1e-3 to 1e30, either sign.
        /// </summary>
        /// <param name="random">The generator.</param>
        /// <param name="index">The row's index; below the edges' count, an edge.</param>
        /// <returns>The four values.</returns>
        private static float[] CartPoleRow(Random random, int index) {
            float[][] edges = {
                new[] { 0f, 0f, 0f, 0f }, new[] { 2.4f, 0.1f, 0.2094395f, -0.1f }, new[] { -2.4f, -0.1f, -0.2094395f, 0.1f },
                new[] { 2.4000003f, 0f, 0.20943953f, 0f }, new[] { 1e-40f, -1e-40f, 1e-40f, -1e-40f }, new[] { 0.01f, 0.02f, 1.5707964f, -3f },
                new[] { 1e5f, -1e5f, 3.4e38f, -3.4e38f },
            };
            if (index < edges.Length)
                return edges[index];
            float Speed() => (float)((random.NextDouble() * 2 - 1) * 4);
            double magnitude = Math.Pow(10, -3 + random.NextDouble() * 33);
            float theta = (float)(random.Next(2) == 0 ? magnitude : -magnitude);
            return new[] { (float)((random.NextDouble() * 2 - 1) * 3), Speed(), theta, Speed() };
        }

        /// <summary>
        ///     One Pendulum state: the edges first (zero, the speed limit, subnormals, half turns), then angles spread
        ///     log-uniformly from 1e-3 to 1e30, either sign, and speeds within twice the limit.
        /// </summary>
        /// <param name="random">The generator.</param>
        /// <param name="index">The row's index; below the edges' count, an edge.</param>
        /// <returns>The two values.</returns>
        private static float[] PendulumRow(Random random, int index) {
            float[][] edges = {
                new[] { 0f, 0f }, new[] { 3.1415927f, 8f }, new[] { -3.1415927f, -8f }, new[] { 1e-40f, -1e-40f }, new[] { 0.5f, 7.999999f },
                new[] { 1e30f, -16f },
            };
            if (index < edges.Length)
                return edges[index];
            double magnitude = Math.Pow(10, -3 + random.NextDouble() * 33);
            return new[] { (float)(random.Next(2) == 0 ? magnitude : -magnitude), (float)((random.NextDouble() * 2 - 1) * 16) };
        }

        /// <summary>Random torques, a float32 <c>(n, 1)</c> batch within [-3, 3] (beyond the clip at ±2).</summary>
        /// <param name="random">The generator.</param>
        /// <param name="n">How many.</param>
        /// <returns>The torques, a new array.</returns>
        private static NDArray Torques(Random random, int n) {
            var values = new float[n, 1];
            for (int i = 0; i < n; i++)
                values[i, 0] = (float)((random.NextDouble() * 2 - 1) * 3);
            return np.array(values);
        }

        /// <summary>A copy of <paramref name="array"/> in another shape, releasing <paramref name="array"/>.</summary>
        /// <param name="array">The array, which this call takes over.</param>
        /// <param name="shape">The new shape.</param>
        /// <returns>The reshaped copy, a new array.</returns>
        private static NDArray Reshaped(NDArray array, params long[] shape) {
            using (array) {
                using NDArray view = array.reshape(new Shape(shape));
                return view.copy();
            }
        }
    }
}
