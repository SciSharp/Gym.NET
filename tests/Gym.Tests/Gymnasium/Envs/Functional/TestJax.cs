#nullable enable
using System;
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
    ///     <see cref="CartPoleFunctional"/>, <see cref="PendulumFunctional"/> and their vector envs (DR-125): ten steps of each
    ///     functional env, plain and jitted, with the state's and observation's dtypes and the reward and flag converting to
    ///     Python scalars, and a hundred steps of each vector env with its batch shapes and no <c>final_*</c> infos.
    /// </summary>
    /// <remarks>
    ///     The file's <c>test_vmap</c> has no counterpart: <c>jax.vmap</c> batches the functions over a leading axis of states,
    ///     actions and keys, and Gym.NET's functional envs take one state (the vector envs batch inside their own step). The
    ///     jit test transforms with <see cref="JaxJit"/>, the identity standing for <c>jax.jit</c>, since every function already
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
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/envs/functional/test_jax.py#L48">tests/envs/functional/test_jax.py (test_jit)</see>.</remarks>
        [TestMethod]
        [DataRow("CartPoleFunctional")]
        [DataRow("PendulumFunctional")]
        public void TestJit(string envClass) => Phys2dFunctionalChecks.TenSteps(envClass, jit: true);

        /// <summary>
        ///     Ten of the vector env's envs for a hundred steps of seeded samples: batched observations of the single space's
        ///     shape, rewards and flags of one value per env, infos without the old autoreset's <c>final_*</c> keys.
        /// </summary>
        /// <param name="envClass">The vector env's class name.</param>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/envs/functional/test_jax.py#L114">tests/envs/functional/test_jax.py (test_vectorized)</see>.</remarks>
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

    /// <summary>The ten-step check both of Gymnasium's phys2d test files run, shared by their two mirrors.</summary>
    internal static class Phys2dFunctionalChecks {
        /// <summary>
        ///     Ten steps of a functional env from <c>PRNGKey(0)</c> with its action space seeded 0 (every function called with
        ///     that same key, as the tests call them): the next state keeps the state's shape and is float32, the observation is
        ///     float32, and the reward and the terminal flag are scalars (Python's <c>float()</c> and <c>bool()</c> take them).
        /// </summary>
        /// <param name="envClass"><c>CartPoleFunctional</c> or <c>PendulumFunctional</c>.</param>
        /// <param name="jit">Whether to transform the env first (the identity standing for <c>jax.jit</c>).</param>
        /// <exception cref="AssertFailedException">Thrown at the first failed check.</exception>
        internal static void TenSteps(string envClass, bool jit) {
            if (envClass == "CartPoleFunctional") {
                var env = new CartPoleFunctional();
                if (jit)
                    env.Transform(JaxJit.Instance);
                Run<CartPoleParams>(env.Initial.Invoke, env.Observation.Invoke, env.Transition.Invoke, env.Reward.Invoke, env.Terminal.Invoke, env.ActionSpace!);
            } else {
                var env = new PendulumFunctional();
                if (jit)
                    env.Transform(JaxJit.Instance);
                Run<PendulumParams>(env.Initial.Invoke, env.Observation.Invoke, env.Transition.Invoke, env.Reward.Invoke, env.Terminal.Invoke, env.ActionSpace!);
            }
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
