#nullable enable
using System;
using System.Linq;
using Gym.Environments.Envs;
using Gym.Environments.Envs.Phys2d;
using Gym.Environments.Envs.Tabular;
using Gym.Envs;
using Gym.Spaces;
using Gym.Vector;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;

namespace Gym.Tests.Gymnasium.Envs.Functional {
    /// <summary>
    ///     Gymnasium's tests of the JAX phys2d envs (<c>tests/envs/functional/test_jax.py</c>), against
    ///     <see cref="CartPoleFunctional"/>, <see cref="PendulumFunctional"/> and their vector envs (DR-150): ten steps of each
    ///     functional env, plain, jitted and vmapped, with the state's and observation's dtypes and the reward and flag
    ///     converting to Python scalars (or batched, one per env), and a hundred steps of each vector env with its batch shapes
    ///     and no <c>final_*</c> infos.
    /// </summary>
    /// <remarks>
    ///     The jit and vmap tests transform with <see cref="Jax.Jit"/> and <see cref="Jax.Vmap"/>, as Gymnasium's transform with
    ///     <c>jax.jit</c> and <c>jax.vmap</c> (DR-134); <see cref="Jax.Jit"/> is the identity, since every function already
    ///     returns the jitted program's result.
    ///     Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/envs/functional/test_jax.py">tests/envs/functional/test_jax.py</see>.
    /// </remarks>
    [TestClass]
    public class TestJax {
        /// <summary>Ten steps of the functional env as built: the shapes and dtypes, a scalar reward and flag.</summary>
        /// <param name="envClass">The functional env's class name.</param>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/envs/functional/test_jax.py#L19">tests/envs/functional/test_jax.py (test_normal)</see>.</remarks>
        [TestMethod]
        [DataRow("CartPoleFunctional")]
        [DataRow("PendulumFunctional")]
        public void TestNormal(string envClass) => Phys2dFunctionalChecks.TenSteps(envClass, jit: false);

        /// <summary>The same ten steps after <c>env.transform(jax.jit)</c>.</summary>
        /// <param name="envClass">The functional env's class name.</param>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/envs/functional/test_jax.py#L51">tests/envs/functional/test_jax.py (test_jit)</see>.</remarks>
        [TestMethod]
        [DataRow("CartPoleFunctional")]
        [DataRow("PendulumFunctional")]
        public void TestJit(string envClass) => Phys2dFunctionalChecks.TenSteps(envClass, jit: true);

        /// <summary>
        ///     Ten steps of ten envs at once after <c>env.transform(jax.vmap)</c> then <c>env.transform(jax.jit)</c>, observed and
        ///     stepped without keys (<c>None</c>, which vmap passes through): the batched state keeps its shape and is float32,
        ///     the rewards are float32 and the flags bool, one per env.
        /// </summary>
        /// <param name="envClass">The functional env's class name.</param>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/envs/functional/test_jax.py#L84">tests/envs/functional/test_jax.py (test_vmap)</see>.</remarks>
        [TestMethod]
        [DataRow("CartPoleFunctional")]
        [DataRow("PendulumFunctional")]
        public void TestVmap(string envClass) => Phys2dFunctionalChecks.TenBatchedSteps(envClass, withKeys: false);

        /// <summary>
        ///     Ten of the vector env's envs for a hundred steps of seeded samples: batched observations of the single space's
        ///     shape, rewards and flags of one value per env, infos without the old autoreset's <c>final_*</c> keys.
        /// </summary>
        /// <param name="envClass">The vector env's class name.</param>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/envs/functional/test_jax.py#L116">tests/envs/functional/test_jax.py (test_vectorized)</see>.</remarks>
        [TestMethod]
        [DataRow("CartPoleJaxVectorEnv")]
        [DataRow("PendulumJaxVectorEnv")]
        public void TestVectorized(string envClass) {
            using VectorEnv<NDArray, NDArray> env = envClass == "CartPoleJaxVectorEnv" ? new CartPoleJaxVectorEnv(numEnvs: 10) : new PendulumJaxVectorEnv(numEnvs: 10);
            env.ActionSpace.Seed(0);
            long[] single = ((Box)env.SingleObservationSpace).Low.shape;
            long[] batched = new long[single.Length + 1];
            batched[0] = 10;
            Array.Copy(single, 0, batched, 1, single.Length);

            using (VectorResetResult<NDArray> reset = env.Reset(0)) {
                CollectionAssert.AreEqual(batched, reset.Observations.shape);
                Assert.IsNotNull(reset.Infos);
            }

            for (int i = 0; i < 100; i++) {
                using NDArray action = env.ActionSpace.Sample();
                using VectorStepResult<NDArray> step = env.Step(action);
                CollectionAssert.AreEqual(batched, step.Observations.shape);
                CollectionAssert.AreEqual(new long[] { 10 }, step.Rewards.shape);
                CollectionAssert.AreEqual(new long[] { 10 }, step.Terminations.shape);
                CollectionAssert.AreEqual(new long[] { 10 }, step.Truncations.shape);
                // These were removed in the new autoreset order.
                foreach (string key in new[] { "final_observation", "final_info", "_final_observation", "_final_info" })
                    Assert.IsFalse(step.Infos.ContainsKey(key), key);
            }
        }
    }

    /// <summary>The ten-step checks both of Gymnasium's phys2d test files run, shared by their two mirrors.</summary>
    internal static class Phys2dFunctionalChecks {
        /// <summary>
        ///     Ten steps of a functional env from <c>PRNGKey(0)</c> with its action space seeded 0 (every function called with
        ///     that same key, as the tests call them): the next state keeps the state's shape and is float32, the observation is
        ///     float32, and the reward and the terminal flag are scalars (Python's <c>float()</c> and <c>bool()</c> take them).
        /// </summary>
        /// <param name="envClass"><c>CartPoleFunctional</c> or <c>PendulumFunctional</c>.</param>
        /// <param name="jit">Whether to transform the env first with <see cref="Jax.Jit"/> (Gymnasium's <c>jax.jit</c>).</param>
        /// <exception cref="AssertFailedException">Thrown at the first failed check.</exception>
        internal static void TenSteps(string envClass, bool jit) {
            if (envClass == "CartPoleFunctional") {
                var env = new CartPoleFunctional();
                if (jit)
                    env.Transform(Jax.Jit);
                Run<CartPoleParams>(env.Initial.Invoke, env.Observation.Invoke, env.Transition.Invoke, env.Reward.Invoke, env.Terminal.Invoke, env.ActionSpace!);
            } else {
                var env = new PendulumFunctional();
                if (jit)
                    env.Transform(Jax.Jit);
                Run<PendulumParams>(env.Initial.Invoke, env.Observation.Invoke, env.Transition.Invoke, env.Reward.Invoke, env.Terminal.Invoke, env.ActionSpace!);
            }
        }

        /// <summary>
        ///     Gymnasium's <c>test_vmap</c>: the functional env transformed with <see cref="Jax.Vmap"/> then <see cref="Jax.Jit"/>,
        ///     ten states drawn from <c>split(PRNGKey(0), 10)</c>, then ten steps of ten sampled actions (the action space seeded
        ///     0, each step's actions stacked as <c>jnp.array([sample() for ...])</c> stacks them): the next state keeps the
        ///     state's shape and is float32, the observation is float32, the rewards float32 and the flags bool, one per env.
        /// </summary>
        /// <param name="envClass"><c>CartPoleFunctional</c> or <c>PendulumFunctional</c>.</param>
        /// <param name="withKeys">
        ///     Whether the functions take the ten keys (<c>tests/functional/test_func_jax_env.py</c>) or <c>None</c>
        ///     (<c>tests/envs/functional/test_jax.py</c>).
        /// </param>
        /// <exception cref="AssertFailedException">Thrown at the first failed check.</exception>
        internal static void TenBatchedSteps(string envClass, bool withKeys) {
            if (envClass == "CartPoleFunctional") {
                var env = new CartPoleFunctional();
                env.Transform(Jax.Vmap);
                env.Transform(Jax.Jit);
                RunBatched<CartPoleParams>(env.Initial.Invoke, env.Observation.Invoke, env.Transition.Invoke, env.Reward.Invoke, env.Terminal.Invoke, env.ActionSpace!, withKeys);
            } else {
                var env = new PendulumFunctional();
                env.Transform(Jax.Vmap);
                env.Transform(Jax.Jit);
                RunBatched<PendulumParams>(env.Initial.Invoke, env.Observation.Invoke, env.Transition.Invoke, env.Reward.Invoke, env.Terminal.Invoke, env.ActionSpace!, withKeys);
            }
        }

        /// <summary>The ten batched steps over one vmapped functional env's functions.</summary>
        /// <typeparam name="TParams">The env's params type.</typeparam>
        /// <param name="initial">The env's batched <c>initial</c>.</param>
        /// <param name="observation">The env's batched <c>observation</c>.</param>
        /// <param name="transition">The env's batched <c>transition</c>.</param>
        /// <param name="reward">The env's batched <c>reward</c>.</param>
        /// <param name="terminal">The env's batched <c>terminal</c>.</param>
        /// <param name="actionSpace">The env's (single) action space, seeded here.</param>
        /// <param name="withKeys">Whether the functions after <c>initial</c> take the keys or <c>None</c>.</param>
        /// <exception cref="AssertFailedException">Thrown at the first failed check.</exception>
        private static void RunBatched<TParams>(Func<object?, TParams?, NDArray> initial, Func<NDArray, object?, TParams?, NDArray> observation,
            Func<NDArray, NDArray, object?, TParams?, NDArray> transition, Func<NDArray, NDArray, NDArray, object?, TParams?, NDArray> reward,
            Func<NDArray, object?, TParams?, NDArray> terminal, Space actionSpace, bool withKeys) where TParams : class {
            const int numEnvs = 10;
            using NDArray rng = JaxRandom.ToArray(JaxRandom.Split(JaxRandom.PrngKey(0), numEnvs));
            NDArray? keys = withKeys ? rng : null;
            NDArray state = initial(rng, null);
            actionSpace.Seed(0);
            for (int i = 0; i < 10; i++) {
                using NDArray obs = observation(state, keys, null);
                NDArray[] samples = Enumerable.Range(0, numEnvs).Select(_ => (NDArray)actionSpace.Sample()!).ToArray();
                using NDArray action = np.stack(samples);
                foreach (NDArray sample in samples)
                    sample.Dispose();
                NDArray nextState = transition(state, action, keys, null);
                using NDArray done = terminal(nextState, keys, null);
                using NDArray stepReward = reward(state, action, nextState, keys, null);

                CollectionAssert.AreEqual(state.shape, nextState.shape);
                Assert.AreEqual(NPTypeCode.Single, nextState.typecode);
                CollectionAssert.AreEqual(new long[] { numEnvs }, stepReward.shape);
                Assert.AreEqual(NPTypeCode.Single, stepReward.typecode);
                CollectionAssert.AreEqual(new long[] { numEnvs }, done.shape);
                Assert.AreEqual(NPTypeCode.Boolean, done.typecode);
                Assert.AreEqual(NPTypeCode.Single, obs.typecode);

                state.Dispose();
                state = nextState;
            }

            state.Dispose();
        }

        /// <summary>The ten steps over one functional env's functions.</summary>
        /// <typeparam name="TParams">The env's params type.</typeparam>
        /// <param name="initial">The env's <c>initial</c>.</param>
        /// <param name="observation">The env's <c>observation</c>.</param>
        /// <param name="transition">The env's <c>transition</c>.</param>
        /// <param name="reward">The env's <c>reward</c>.</param>
        /// <param name="terminal">The env's <c>terminal</c>.</param>
        /// <param name="actionSpace">The env's action space, seeded here.</param>
        /// <exception cref="AssertFailedException">Thrown at the first failed check.</exception>
        private static void Run<TParams>(Func<object?, TParams?, NDArray> initial, Func<NDArray, object?, TParams?, NDArray> observation,
            Func<NDArray, NDArray, object?, TParams?, NDArray> transition, Func<NDArray, NDArray, NDArray, object?, TParams?, NDArray> reward,
            Func<NDArray, object?, TParams?, NDArray> terminal, Space actionSpace) where TParams : class {
            using NDArray rng = JaxRandom.ToArray(JaxRandom.PrngKey(0));
            NDArray state = initial(rng, null);
            actionSpace.Seed(0);
            for (int i = 0; i < 10; i++) {
                using NDArray obs = observation(state, rng, null);
                using NDArray action = (NDArray)actionSpace.Sample()!;
                NDArray nextState = transition(state, action, rng, null);
                using NDArray stepReward = reward(state, action, nextState, rng, null);
                using NDArray done = terminal(nextState, rng, null);

                CollectionAssert.AreEqual(state.shape, nextState.shape);
                Assert.AreEqual(0, stepReward.ndim, "float(reward) takes a scalar");
                Assert.AreEqual(0, done.ndim, "bool(terminal) takes a scalar");
                Assert.AreEqual(NPTypeCode.Single, nextState.typecode);
                Assert.AreEqual(NPTypeCode.Single, obs.typecode);

                state.Dispose();
                state = nextState;
            }

            state.Dispose();
        }
    }
}
