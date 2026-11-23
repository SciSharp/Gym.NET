#nullable enable
using System.Linq;
using System.Runtime.CompilerServices;
using Gym.Environments.Envs;
using Gym.Environments.Envs.Tabular;
using Gym.Spaces;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;

namespace Gym.Tests.Gymnasium.Functional {
    /// <summary>
    ///     Gymnasium's tests of the JAX Blackjack functional env (<c>tests/functional/test_jax_blackjack.py</c>), against
    ///     <see cref="BlackjackFunctional"/> (DR-121): ten steps of seeded sampled actions with keys split as the tests split
    ///     them, the state's and the observation's dtypes, and the reward and flag converting to Python scalars; and ten steps
    ///     of ten envs at once through the vmapped functions (DR-134).
    /// </summary>
    /// <remarks>
    ///     The jit and vmap tests transform with <see cref="Jax.Jit"/> and <see cref="Jax.Vmap"/>, as Gymnasium's transform with
    ///     <c>jax.jit</c> and <c>jax.vmap</c>; <see cref="Jax.Jit"/> is the identity (the tabular ids register no vector entry
    ///     point, so only these functions batch).
    ///     Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/functional/test_jax_blackjack.py">tests/functional/test_jax_blackjack.py</see>.
    /// </remarks>
    [TestClass]
    public class TestJaxBlackjack {
        /// <summary>Tests to ensure that blackjack env step and reset functions return the correct types.</summary>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/functional/test_jax_blackjack.py#L12">tests/functional/test_jax_blackjack.py (test_normal_BlackjackFunctional)</see>.</remarks>
        [TestMethod]
        public void TestNormalBlackjackFunctional() => Run(jit: false);

        /// <summary>Tests the Jax BlackJack env, but in a jitted context.</summary>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/functional/test_jax_blackjack.py#L56">tests/functional/test_jax_blackjack.py (test_jit_BlackjackFunctional)</see>.</remarks>
        [TestMethod]
        public void TestJitBlackjackFunctional() => Run(jit: true);

        /// <summary>
        ///     Tests the Jax Blackjack env with vmap: ten envs from ten of <c>split(PRNGKey(0), 11)</c>'s keys (the first kept as
        ///     the entropy source, split again into eleven at every step), ten steps of ten sampled actions, the batched
        ///     rewards float32 and flags bool, one per env, and the first three envs' observations int32.
        /// </summary>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/tests/functional/test_jax_blackjack.py#L99">tests/functional/test_jax_blackjack.py (test_vmap_BlackJack)</see>.</remarks>
        [TestMethod]
        public void TestVmapBlackJack() {
            const int numEnvs = 10;
            var env = new BlackjackFunctional();
            // rng, *split_rng = jrng.split(jrng.PRNGKey(0), num_envs + 1): one key kept, ten for the envs.
            (uint, uint)[] split = JaxRandom.Split(JaxRandom.PrngKey(0), numEnvs + 1);
            (uint, uint) rng = split[0];
            NDArray splitRng = JaxRandom.ToArray(split[1..]);
            env.Transform(Jax.Vmap);
            env.Transform(Jax.Jit);
            BlackjackState state = env.Initial(splitRng);
            env.ActionSpace!.Seed(0);

            try {
                for (int i = 0; i < 10; i++) {
                    using NDArray obs = env.Observation(state, splitRng);
                    NDArray[] samples = Enumerable.Range(0, numEnvs).Select(_ => (NDArray)env.ActionSpace.Sample()!).ToArray();
                    using NDArray action = np.stack(samples);
                    foreach (NDArray sample in samples)
                        sample.Dispose();
                    split = JaxRandom.Split(rng, numEnvs + 1);
                    rng = split[0];
                    splitRng.Dispose();
                    splitRng = JaxRandom.ToArray(split[1..]);
                    BlackjackState nextState = env.Transition(state, action, splitRng);
                    using NDArray terminal = env.Terminal(nextState, splitRng);
                    using NDArray reward = env.Reward(state, action, nextState, splitRng);

                    Assert.AreEqual(((ITuple)state).Length, ((ITuple)nextState).Length);
                    CollectionAssert.AreEqual(new long[] { numEnvs }, reward.shape);
                    Assert.AreEqual(NPTypeCode.Single, reward.typecode);
                    CollectionAssert.AreEqual(new long[] { numEnvs }, terminal.shape);
                    Assert.AreEqual(NPTypeCode.Boolean, terminal.typecode);
                    for (int env0 = 0; env0 < 3; env0++) {
                        using NDArray row = obs[env0];
                        Assert.AreEqual(NPTypeCode.Int32, row.typecode);
                    }

                    state.Dispose();
                    state = nextState;
                }
            } finally {
                state.Dispose();
                splitRng.Dispose();
            }
        }

        /// <summary>
        ///     The two tests' body: the jit test transforms the env and observes the state with the outer key, the normal test
        ///     with the split one, as Gymnasium's two tests do.
        /// </summary>
        /// <param name="jit">Whether to transform the env first with <see cref="Jax.Jit"/> (Gymnasium's <c>jax.jit</c>).</param>
        private static void Run(bool jit) {
            var env = new BlackjackFunctional();
            if (jit)
                env.Transform(Jax.Jit);
            (uint, uint)[] split = JaxRandom.Split(JaxRandom.PrngKey(0));
            (uint, uint) splitRng = split[0], rng = split[1];
            BlackjackState state = Keyed(splitRng, key => env.Initial(key));
            env.ActionSpace!.Seed(0);

            for (int i = 0; i < 10; i++) {
                (uint, uint) observedWith = jit ? rng : splitRng;
                using NDArray obs = Keyed(observedWith, key => env.Observation(state, key));
                using NDArray action = (NDArray)env.ActionSpace.Sample()!;
                split = JaxRandom.Split(rng);
                (splitRng, rng) = (split[0], split[1]);
                BlackjackState nextState = Keyed(splitRng, key => env.Transition(state, action, key));
                using NDArray reward = Keyed(splitRng, key => env.Reward(state, action, nextState, key));
                using NDArray terminal = Keyed(splitRng, key => env.Terminal(nextState, key));

                Assert.AreEqual(((ITuple)state).Length, ((ITuple)nextState).Length);
                // float(reward) and bool(terminal) succeed: both are scalars.
                Assert.AreEqual(0, reward.ndim);
                Assert.AreEqual(0, terminal.ndim);

                Assert.AreEqual(NPTypeCode.Single, nextState.DealerHand.typecode);
                Assert.AreEqual(NPTypeCode.Single, nextState.PlayerHand.typecode);
                Assert.AreEqual(NPTypeCode.Int32, nextState.DealerCards.typecode);
                Assert.AreEqual(NPTypeCode.Int32, nextState.PlayerCards.typecode);
                Assert.AreEqual(NPTypeCode.Int32, nextState.Done.typecode);

                using (NDArray key = JaxRandom.ToArray(rng))
                    Assert.AreEqual(NPTypeCode.UInt32, key.typecode);
                Assert.AreEqual(NPTypeCode.Int32, obs.typecode);
                CollectionAssert.AreEqual(new long[] { 3 }, obs.shape);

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
