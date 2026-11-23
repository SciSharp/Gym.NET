#nullable enable
using System.Runtime.CompilerServices;
using Gym.Environments.Envs.Tabular;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;

namespace Gym.Tests.Gymnasium.Functional {
    /// <summary>
    ///     Gymnasium's tests of the JAX CliffWalking functional env (<c>tests/functional/test_jax_cliffwalking.py</c>), against
    ///     <see cref="CliffWalkingFunctional"/> (DR-121): ten steps of seeded sampled <c>(1,)</c> actions with keys split as the
    ///     tests split them, the state's and the observation's dtypes, and the reward and flag converting to Python scalars.
    /// </summary>
    /// <remarks>
    ///     The file's vmap test (named <c>test_vmap_BlackJack</c> there too) has no counterpart: <c>jax.vmap</c> batches the
    ///     functions over a leading axis of states and keys, and Gym.NET's functional envs take one state. The jit test
    ///     transforms with <see cref="JaxJit"/>, the identity standing for <c>jax.jit</c>.
    ///     Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/functional/test_jax_cliffwalking.py">tests/functional/test_jax_cliffwalking.py</see>.
    /// </remarks>
    [TestClass]
    public class TestJaxCliffwalking {
        /// <summary>Tests to ensure that cliffwalking env step and reset functions return the correct types.</summary>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/functional/test_jax_cliffwalking.py#L12">tests/functional/test_jax_cliffwalking.py (test_normal_CliffWalkingFunctional)</see>.</remarks>
        [TestMethod]
        public void TestNormalCliffWalkingFunctional() => Run(jit: false);

        /// <summary>Tests the Jax CliffWalkingFunctional env, but in a jitted context.</summary>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/functional/test_jax_cliffwalking.py#L50">tests/functional/test_jax_cliffwalking.py (test_jit_CliffWalkingFunctional)</see>.</remarks>
        [TestMethod]
        public void TestJitCliffWalkingFunctional() => Run(jit: true);

        /// <summary>The two tests' body (both observe with the outer key, as Gymnasium's two do).</summary>
        /// <param name="jit">Whether to transform the env first (the identity standing for <c>jax.jit</c>).</param>
        private static void Run(bool jit) {
            var env = new CliffWalkingFunctional();
            if (jit)
                env.Transform(JaxJit.Instance);
            (uint, uint)[] split = JaxRandom.Split(JaxRandom.PrngKey(0));
            (uint, uint) splitRng = split[0], rng = split[1];
            CliffWalkingState state = Keyed(splitRng, key => env.Initial(key));
            env.ActionSpace!.Seed(0);

            for (int i = 0; i < 10; i++) {
                using NDArray obs = Keyed(rng, key => env.Observation(state, key));
                using NDArray action = (NDArray)env.ActionSpace.Sample()!;
                split = JaxRandom.Split(rng);
                (splitRng, rng) = (split[0], split[1]);
                CliffWalkingState nextState = Keyed(splitRng, key => env.Transition(state, action, key));
                using NDArray reward = Keyed(splitRng, key => env.Reward(state, action, nextState, key));
                using NDArray terminal = Keyed(splitRng, key => env.Terminal(nextState, key));

                Assert.AreEqual(((ITuple)state).Length, ((ITuple)nextState).Length);
                // float(reward) and bool(terminal) succeed: both are scalars.
                Assert.AreEqual(0, reward.ndim);
                Assert.AreEqual(0, terminal.ndim);

                Assert.AreEqual(NPTypeCode.Int32, nextState.PlayerPosition.typecode);
                Assert.AreEqual(NPTypeCode.Int32, nextState.LastAction.typecode);
                Assert.AreEqual(NPTypeCode.Boolean, nextState.Fallen.typecode);

                using (NDArray key = JaxRandom.ToArray(rng))
                    Assert.AreEqual(NPTypeCode.UInt32, key.typecode);
                Assert.AreEqual(NPTypeCode.Int32, obs.typecode);

                state.Dispose();
                state = nextState;
            }

            state.Dispose();
        }

        /// <summary>Calls a function with a key as the array JAX's legacy keys are, released after the call.</summary>
        /// <typeparam name="T">The function's result.</typeparam>
        /// <param name="key">The key.</param>
        /// <param name="call">The function.</param>
        /// <returns>What it returned.</returns>
        private static T Keyed<T>((uint, uint) key, System.Func<NDArray, T> call) {
            using NDArray array = JaxRandom.ToArray(key);
            return call(array);
        }
    }
}
