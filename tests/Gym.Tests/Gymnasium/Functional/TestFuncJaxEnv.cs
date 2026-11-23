#nullable enable
using System.Collections.Generic;
using System.Linq;
using Gym.Tests.Gymnasium.Envs.Functional;
using Gym.Vector;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;

namespace Gym.Tests.Gymnasium.Functional {
    /// <summary>
    ///     Gymnasium's tests of the functional JAX envs (<c>tests/functional/test_func_jax_env.py</c>), against the phys2d
    ///     functional envs and <c>phys2d/Pendulum-v0</c>'s vector envs (DR-125): ten steps of each functional env without a
    ///     transform, jitted and vmapped, and the episode lengths a 2-env Pendulum batch sees through 1,000 steps in every
    ///     vectorization mode.
    /// </summary>
    /// <remarks>
    ///     Gymnasium skips this whole module on its CI ("Github CI is running forever"); these run in a second. The jit and
    ///     vmap tests transform with <see cref="Gym.Environments.Envs.Jax.Jit"/> and <see cref="Gym.Environments.Envs.Jax.Vmap"/>
    ///     (DR-134).
    ///     Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/functional/test_func_jax_env.py">tests/functional/test_func_jax_env.py</see>.
    /// </remarks>
    [TestClass]
    public class TestFuncJaxEnv {
        /// <summary>Tests the environment without transforming the environment.</summary>
        /// <param name="envClass">The functional env's class name.</param>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/functional/test_func_jax_env.py#L20">tests/functional/test_func_jax_env.py (test_without_transform)</see>.</remarks>
        [TestMethod]
        [DataRow("CartPoleFunctional")]
        [DataRow("PendulumFunctional")]
        public void TestWithoutTransform(string envClass) => Phys2dFunctionalChecks.TenSteps(envClass, jit: false);

        /// <summary>Tests jitting the functional instance functions.</summary>
        /// <param name="envClass">The functional env's class name.</param>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/functional/test_func_jax_env.py#L53">tests/functional/test_func_jax_env.py (test_jit)</see>.</remarks>
        [TestMethod]
        [DataRow("CartPoleFunctional")]
        [DataRow("PendulumFunctional")]
        public void TestJit(string envClass) => Phys2dFunctionalChecks.TenSteps(envClass, jit: true);

        /// <summary>
        ///     Tests vmap of functional instance functions with transform: ten envs' states, actions and keys through the
        ///     functions transformed with <c>jax.vmap</c> then <c>jax.jit</c>, ten steps of batched shapes and dtypes.
        /// </summary>
        /// <param name="envClass">The functional env's class name.</param>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/functional/test_func_jax_env.py#L87">tests/functional/test_func_jax_env.py (test_vmap)</see>.</remarks>
        [TestMethod]
        [DataRow("CartPoleFunctional")]
        [DataRow("PendulumFunctional")]
        public void TestVmap(string envClass) => Phys2dFunctionalChecks.TenBatchedSteps(envClass, withKeys: true);

        /// <summary>
        ///     Tests that the number of steps in an episode is the same: two Pendulums made with <c>make_vec</c> end together at
        ///     the 200-step limit, at steps 199, 399, ... of 1,000 (each end followed by the step that resets them, as
        ///     Gymnasium's test steps once more), whichever vectorization mode builds them.
        /// </summary>
        /// <param name="vectorizationMode">The mode's value.</param>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/functional/test_func_jax_env.py#L120">tests/functional/test_func_jax_env.py (test_equal_episode_length)</see>.</remarks>
        [TestMethod]
        [DataRow("vector_entry_point")]
        [DataRow("sync")]
        [DataRow("async")]
        public void TestEqualEpisodeLength(string vectorizationMode) {
            using VectorEnv<NDArray, NDArray> env = MakeVec<NDArray, NDArray>("phys2d/Pendulum-v0", 2, vectorizationMode);
            // By default, the total number of steps per episode is 200.
            var expectedDones = new HashSet<int> { 199, 399, 599, 799, 999 };
            env.ActionSpace.Seed(0);
            env.Reset().Dispose();
            for (int t = 0; t < 1000; t++) {
                using NDArray actions = env.ActionSpace.Sample();
                bool done;
                using (VectorStepResult<NDArray> step = env.Step(actions))
                    done = step.Terminations.ToArray<bool>().Zip(step.Truncations.ToArray<bool>(), (te, tr) => te || tr).Any(flag => flag);
                Assert.AreEqual(expectedDones.Contains(t), done, $"t = {t}");
                if (done)
                    env.Step(actions).Dispose();
            }
        }
    }
}
