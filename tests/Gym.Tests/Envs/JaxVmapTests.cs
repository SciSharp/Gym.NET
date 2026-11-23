#nullable enable
using System;
using System.Globalization;
using System.Linq;
using Gym.Environments.Envs;
using Gym.Environments.Envs.Phys2d;
using Gym.Environments.Envs.Tabular;
using Gym.Envs;
using Gym.Exceptions;
using Gym.Tests.Gymnasium.Functional;
using Gym.Vector;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;

namespace Gym.Tests.Envs {
    /// <summary>
    ///     <see cref="Jax.Vmap"/> and <see cref="Jax.Jit"/> on Gym.NET's JAX functional envs without Python (DR-134…DR-137):
    ///     CartPole's batched transition against the bits <c>jax.jit(jax.vmap(transition))</c> returned on JAX 0.12.1 (the
    ///     reference CPU: AVX2 and FMA), the other functions equal to the single functions row by row, params for every row,
    ///     two leading axes, empty batches, the refusals and errors, and the vector envs' <c>FuncEnv</c> taking batches. The live
    ///     parity suite holds the batched functions to Gymnasium's call by call; these pin the facts it found.
    /// </summary>
    [TestClass]
    public class JaxVmapTests {
        /// <summary>
        ///     CartPole's vmapped transition is XLA's vector program, not the single program per cart: a batch of 3 with the
        ///     defaults compiled in (the vector numerator for the first two carts, the last cart's <c>theta_dot</c> from the
        ///     scalar remainder), and a batch of 8 with per-env params of equal values (<c>force_mag=5.0, tau=0.05</c>; every
        ///     cart's <c>theta_dot</c> from the scalar numerator, <c>x_dot</c> from the vector one). The bits are Gymnasium's;
        ///     the same carts stepped one by one differ in at least one bit.
        /// </summary>
        /// <param name="stateBits">The carts' float32 states, row after row, as bit patterns.</param>
        /// <param name="actions">The int32 actions, one per cart.</param>
        /// <param name="expectedBits">The bits of Gymnasium's batched next states.</param>
        /// <param name="withParams">Whether params (<c>force_mag=5.0, tau=0.05</c>) are passed for every cart.</param>
        [TestMethod]
        [DataRow("3FBB64D0 3F8DE62C 3C16A80A BF4567CB C0090851 BED6F977 BD60EFAE BFD18985 C00A9F23 3FE60536 3DBB3B2E BF74ACE7",
            new[] { 0, 1, 0 },
            "3FBE3B56 3F4402C9 BBCC0B8D BEF3873C C00991E6 BD947CE2 BDB38520 BFF8D271 C0085249 3FB8B648 3D941547 BF231C52",
            false, DisplayName = "3 carts, defaults")]
        [DataRow("3F284C6C BF542A21 BE8D0350 BFDEC8B9 3FC07926 3FBE32A1 3D8308B7 3F538108 3E566CF1 3FC87B3B 3E420F78 BFE5235A "
            + "3FDB96D5 BFD6EC7C 3E0D19AE BF957538 3FDF231B 3E18D7B7 BDF61D31 BE8E80BF C010E673 BFAD2159 3DD1A9CD 3F07A65D "
            + "3F0DC905 BED667D1 3E98BE2E 3FDD91A5 3F63FE76 3F0AA9CC 3DE79037 BECCBD73",
            new[] { 0, 1, 0, 1, 0, 1, 0, 1 },
            "3F1DB0B7 BF95913B BEB991DB BFC8D71E 3FC9FBAE 3FF17E18 3DD7A2BA 3F027B92 3E934F1E 3F8C8AF6 3DCCCF75 BFA79E7D "
            + "3FD0D7CF BFA71287 3DA2A262 BFB6F8A4 3FE017A7 BE652F39 BE094EAC BC1C7ADC C0153A7C BF7860F4 3E03F62C 3E7B692D "
            + "3F086CD3 BF677680 3EC50E82 40116B1B 3F6AED5A 3F6B2214 3DBE9D86 BF2CC88F",
            true, DisplayName = "8 carts, params")]
        public void CartPoleTransition_IsXlasVectorProgram(string stateBits, int[] actions, string expectedBits, bool withParams) {
            var env = new CartPoleFunctional();
            env.Transform(Jax.Jit);
            env.Transform(Jax.Vmap);
            CartPoleParams? @params = withParams ? new CartPoleParams(ForceMag: 5.0, Tau: 0.05) : null;
            using NDArray states = FromBits(stateBits, actions.Length, 4);
            using NDArray batch = np.array(actions);

            using (NDArray next = env.Transition(states, batch, null, @params))
                Assert.AreEqual(expectedBits, Bits(next));

            // One cart at a time runs the single program, which differs: the batch is not the rows.
            var single = new CartPoleFunctional();
            string rows = string.Join(" ", Enumerable.Range(0, actions.Length).Select(i => {
                using NDArray state = states[i];
                using NDArray action = NDArray.Scalar(actions[i]);
                using NDArray next = single.Transition(state, action, null, @params);
                return Bits(next);
            }));
            Assert.AreNotEqual(expectedBits, rows);
        }

        /// <summary>
        ///     CartPole's vmapped <c>initial</c> with params is the program XLA compiles for the batch size (DR-135): at 4 carts
        ///     (and 20 to 23, 28 to 31, 36 to 39, 44 to 47) it scales the first <c>4 * (n / 4)</c> carts unfused. Four carts from
        ///     <c>split(PRNGKey(5), 4)</c> with per-env <c>x_init=0.2</c> give the bits Gymnasium's vmapped <c>initial</c>
        ///     returned on JAX 0.12.1; the single program, one cart at a time, differs.
        /// </summary>
        [TestMethod]
        public void CartPoleInitial_WithParams_IsXlasBatchProgram() {
            var env = new CartPoleFunctional();
            env.Transform(Jax.Vmap);
            var @params = new CartPoleParams(XInit: 0.2);
            (uint, uint)[] keys = JaxRandom.Split(JaxRandom.PrngKey(5), 4);
            using NDArray keyArray = JaxRandom.ToArray(keys);
            const string expected = "3D83EAF2 3E199A67 BDCA5300 3E20E3BD BE2A7856 BDDDD41A BE1EC85A BDBD9E07 3E3AEAF1 3DD3D352 BDEF5D4D 3D07214C BE1EDEAA 3C609530 3E18513D 3E27FE47";
            using (NDArray states = env.Initial(keyArray, @params))
                Assert.AreEqual(expected, Bits(states));

            var single = new CartPoleFunctional();
            string rows = string.Join(" ", keys.Select(key => {
                using NDArray k = JaxRandom.ToArray(key);
                using NDArray state = single.Initial(k, @params);
                return Bits(state);
            }));
            Assert.AreNotEqual(expected, rows);

            foreach ((int count, int unfused) in new[] {
                         (1, 0), (3, 0), (4, 4), (5, 0), (12, 0), (15, 0), (19, 0), (20, 20), (21, 20), (23, 20), (24, 0), (27, 0), (28, 28),
                         (31, 28), (32, 0), (36, 36), (39, 36), (40, 0), (44, 44), (47, 44), (48, 0), (52, 0), (140, 0), (1025, 0),
                     })
                Assert.AreEqual(unfused, CartPoleFunctional.UnfusedInitialRows(count), $"{count} carts");
        }

        /// <summary>
        ///     Where XLA's vmapped CartPole transition computes <c>theta_dot</c> in its scalar remainder, as measured: with the
        ///     defaults the last cart's except at 9 to 15 carts (DR-127); with params the last cart's except at 9 to 16 carts
        ///     and multiples of 8, every cart's at exactly 8 (DR-135).
        /// </summary>
        [TestMethod]
        public void CartPoleRemainder_IsTheMeasuredRule() {
            foreach (int count in new[] { 2, 3, 7, 8, 16, 17, 24, 65 })
                Assert.IsTrue(CartPoleFunctional.RemainderThetaDot(count, count - 1, traced: false), $"defaults, {count} carts: the last");
            foreach (int count in new[] { 9, 12, 15 })
                Assert.IsFalse(Enumerable.Range(0, count).Any(i => CartPoleFunctional.RemainderThetaDot(count, i, traced: false)), $"defaults, {count} carts: none");
            Assert.IsFalse(CartPoleFunctional.RemainderThetaDot(17, 15, traced: false), "defaults: only the last cart");

            foreach (int count in new[] { 2, 3, 7, 17, 20, 31, 33, 65, 255, 1025 })
                Assert.IsTrue(CartPoleFunctional.RemainderThetaDot(count, count - 1, traced: true) && !CartPoleFunctional.RemainderThetaDot(count, 0, traced: true), $"params, {count} carts: the last only");
            Assert.IsTrue(Enumerable.Range(0, 8).All(i => CartPoleFunctional.RemainderThetaDot(8, i, traced: true)), "params, 8 carts: every cart");
            foreach (int count in new[] { 9, 12, 16, 24, 32, 64, 512, 1024 })
                Assert.IsFalse(Enumerable.Range(0, count).Any(i => CartPoleFunctional.RemainderThetaDot(count, i, traced: true)), $"params, {count} carts: none");
        }

        /// <summary>
        ///     Every other function of the four JAX envs batches row by row, which is XLA's vmapped program for them (measured):
        ///     Pendulum's five functions on 5 rows, with the defaults and with one params value for every row (DR-135), equal
        ///     the single functions' rows bit for bit; the rows stack along a new leading axis.
        /// </summary>
        /// <param name="withParams">Whether params (<c>g=9.0</c>) are passed.</param>
        [TestMethod]
        [DataRow(false, DisplayName = "defaults")]
        [DataRow(true, DisplayName = "params")]
        public void PendulumFunctions_AreTheRowsStacked(bool withParams) {
            const int n = 5;
            PendulumParams? @params = withParams ? new PendulumParams(G: 9.0) : null;
            var batched = new PendulumFunctional();
            batched.Transform(Jax.Vmap);
            var single = new PendulumFunctional();
            (uint, uint)[] keys = JaxRandom.Split(JaxRandom.PrngKey(11), n);
            using NDArray keyArray = JaxRandom.ToArray(keys);
            using NDArray actions = np.array(new float[,] { { -2.5f }, { -1f }, { 0f }, { 0.75f }, { 3f } });

            using NDArray state = batched.Initial(keyArray, @params);
            using NDArray next = batched.Transition(state, actions, keyArray, @params);
            using NDArray obs = batched.Observation(next, keyArray, @params);
            using NDArray reward = batched.Reward(state, actions, next, keyArray, @params);
            using NDArray terminal = batched.Terminal(next, keyArray, @params);
            CollectionAssert.AreEqual(new long[] { n, 2 }, state.shape);
            CollectionAssert.AreEqual(new long[] { n, 3 }, obs.shape);
            CollectionAssert.AreEqual(new long[] { n }, reward.shape);
            CollectionAssert.AreEqual(new long[] { n }, terminal.shape);
            Assert.AreEqual(NPTypeCode.Boolean, terminal.typecode);

            for (int i = 0; i < n; i++) {
                using NDArray key = JaxRandom.ToArray(keys[i]);
                using NDArray action = actions[i];
                using NDArray rowState = single.Initial(key, @params);
                using NDArray rowNext = single.Transition(rowState, action, key, @params);
                using NDArray rowObs = single.Observation(rowNext, key, @params);
                using NDArray rowReward = single.Reward(rowState, action, rowNext, key, @params);
                using NDArray batchState = state[i], batchNext = next[i], batchObs = obs[i], batchReward = reward[i];
                Assert.AreEqual(Bits(rowState), Bits(batchState), $"initial, row {i}");
                Assert.AreEqual(Bits(rowNext), Bits(batchNext), $"transition, row {i}");
                Assert.AreEqual(Bits(rowObs), Bits(batchObs), $"observation, row {i}");
                Assert.AreEqual(Bits(rowReward), Bits(batchReward), $"reward, row {i}");
            }
        }

        /// <summary>
        ///     <c>jit</c> then <c>vmap</c> and <c>vmap</c> then <c>jit</c> give the same functions, as they do in JAX (measured):
        ///     both orders return the same CartPole batch.
        /// </summary>
        [TestMethod]
        public void JitAndVmap_InEitherOrder_AreTheSame() {
            var jitFirst = new CartPoleFunctional();
            jitFirst.Transform(Jax.Jit);
            jitFirst.Transform(Jax.Vmap);
            var vmapFirst = new CartPoleFunctional();
            vmapFirst.Transform(Jax.Vmap);
            vmapFirst.Transform(Jax.Jit);
            using NDArray keys = JaxRandom.ToArray(JaxRandom.Split(JaxRandom.PrngKey(4), 6));
            using NDArray actions = np.array(new[] { 1, 0, 1, 1, 0, 0 });
            using NDArray state = jitFirst.Initial(keys);
            using NDArray other = vmapFirst.Initial(keys);
            Assert.AreEqual(Bits(state), Bits(other));
            using NDArray next = jitFirst.Transition(state, actions, keys);
            using NDArray otherNext = vmapFirst.Transition(state, actions, keys);
            Assert.AreEqual(Bits(next), Bits(otherNext));
        }

        /// <summary>
        ///     A second vmap maps two leading axes where row by row is exact (DR-137): Pendulum's transition over <c>(2, 3)</c>
        ///     batches equals one vmap over the flattened 6, reshaped; CliffWalking's state record maps each of its arrays.
        /// </summary>
        [TestMethod]
        public void SecondVmap_MapsTwoAxes() {
            var twice = new PendulumFunctional();
            twice.Transform(Jax.Vmap);
            twice.Transform(Jax.Vmap);
            var once = new PendulumFunctional();
            once.Transform(Jax.Vmap);
            using NDArray flatKeys = JaxRandom.ToArray(JaxRandom.Split(JaxRandom.PrngKey(5), 6));
            using NDArray keys = flatKeys.reshape(2, 3, 2);
            using NDArray flatActions = np.array(new float[,] { { 1f }, { -1f }, { 0.5f }, { 2f }, { -0.25f }, { 0f } });
            using NDArray actions = flatActions.reshape(2, 3, 1);

            using NDArray state = twice.Initial(keys);
            CollectionAssert.AreEqual(new long[] { 2, 3, 2 }, state.shape);
            using NDArray next = twice.Transition(state, actions, keys);
            using NDArray flatState = once.Initial(flatKeys);
            using NDArray flatNext = once.Transition(flatState, flatActions, flatKeys);
            CollectionAssert.AreEqual(new long[] { 2, 3, 2 }, next.shape);
            Assert.AreEqual(Bits(flatNext), Bits(next));

            var cliff = new CliffWalkingFunctional();
            cliff.Transform(Jax.Vmap);
            cliff.Transform(Jax.Vmap);
            using CliffWalkingState cliffState = cliff.Initial(keys);
            CollectionAssert.AreEqual(new long[] { 2, 3, 2 }, cliffState.PlayerPosition.shape);
            CollectionAssert.AreEqual(new long[] { 2, 3 }, cliffState.Fallen.shape);
            using NDArray cliffObs = cliff.Observation(cliffState, keys);
            CollectionAssert.AreEqual(new long[] { 2, 3, 1 }, cliffObs.shape);
        }

        /// <summary>
        ///     A second vmap refuses where XLA's two-level programs place their values otherwise (DR-137, measured):
        ///     <c>NotImplementedError</c> rather than other bits for CartPole's transition, CartPole's <c>initial</c> with params
        ///     and Pendulum's reward; CartPole's other functions, and its <c>initial</c> without params, map two axes.
        /// </summary>
        [TestMethod]
        public void SecondVmap_OfCartPolesTransition_Refuses() {
            var env = new CartPoleFunctional();
            env.Transform(Jax.Vmap);
            env.Transform(Jax.Vmap);
            using NDArray flatKeys = JaxRandom.ToArray(JaxRandom.Split(JaxRandom.PrngKey(2), 4));
            using NDArray keys = flatKeys.reshape(2, 2, 2);
            using NDArray state = env.Initial(keys);
            CollectionAssert.AreEqual(new long[] { 2, 2, 4 }, state.shape);
            using NDArray actions = np.array(new[,] { { 0, 1 }, { 1, 0 } });
            NotImplementedError error = Assert.ThrowsExactly<NotImplementedError>(() => env.Transition(state, actions, keys));
            StringAssert.Contains(error.Message, "CartPoleFunctional's transition vmapped twice");
            using NDArray terminal = env.Terminal(state, keys);
            CollectionAssert.AreEqual(new long[] { 2, 2 }, terminal.shape);
            StringAssert.Contains(Assert.ThrowsExactly<NotImplementedError>(() => env.Initial(keys, new CartPoleParams())).Message,
                "CartPoleFunctional's initial vmapped twice with params");

            var pendulum = new PendulumFunctional();
            pendulum.Transform(Jax.Vmap);
            pendulum.Transform(Jax.Vmap);
            using NDArray pendulums = pendulum.Initial(keys);
            using NDArray torques = np.zeros(new Shape(2, 2, 1), np.float32);
            using NDArray next = pendulum.Transition(pendulums, torques, keys);
            CollectionAssert.AreEqual(new long[] { 2, 2, 2 }, next.shape);
            StringAssert.Contains(Assert.ThrowsExactly<NotImplementedError>(() => pendulum.Reward(pendulums, torques, next, keys)).Message,
                "PendulumFunctional's reward vmapped twice");
        }

        /// <summary>
        ///     An empty batch runs the function once on zero-filled rows, as JAX traces it, and returns empty arrays of the row
        ///     shapes; its errors are the single function's (a <c>None</c> CartPole action still raises <c>TypeError</c>).
        /// </summary>
        [TestMethod]
        public void EmptyBatch_ReturnsEmptyArrays() {
            var cartPole = new CartPoleFunctional();
            cartPole.Transform(Jax.Vmap);
            using NDArray keys = JaxRandom.ToArray(Array.Empty<(uint, uint)>());
            CollectionAssert.AreEqual(new long[] { 0, 2 }, keys.shape);
            using NDArray state = cartPole.Initial(keys);
            CollectionAssert.AreEqual(new long[] { 0, 4 }, state.shape);
            Assert.AreEqual(NPTypeCode.Single, state.typecode);
            using NDArray actions = np.zeros(new Shape(0), np.int32);
            using NDArray next = cartPole.Transition(state, actions, keys);
            CollectionAssert.AreEqual(new long[] { 0, 4 }, next.shape);
            using NDArray reward = cartPole.Reward(state, actions, next, keys);
            CollectionAssert.AreEqual(new long[] { 0 }, reward.shape);
            Assert.AreEqual(NPTypeCode.Single, reward.typecode);
            using NDArray terminal = cartPole.Terminal(next, keys);
            CollectionAssert.AreEqual(new long[] { 0 }, terminal.shape);
            Assert.AreEqual(NPTypeCode.Boolean, terminal.typecode);
            Assert.ThrowsExactly<TypeError>(() => cartPole.Transition(state, null!, keys));
        }

        /// <summary>
        ///     Arguments vmap cannot map raise <c>ValueError</c> (Gym.NET's texts, DR-136): leading sizes that differ, a 0-d
        ///     argument, a value with no axis, and no array at all.
        /// </summary>
        [TestMethod]
        public void UnmappableArguments_RaiseValueError() {
            var env = new PendulumFunctional();
            env.Transform(Jax.Vmap);
            using NDArray keys = JaxRandom.ToArray(JaxRandom.Split(JaxRandom.PrngKey(1), 4));
            using NDArray state = env.Initial(keys);
            using NDArray three = np.zeros(new Shape(3, 1), np.float32);
            using NDArray scalar = NDArray.Scalar(1f);

            StringAssert.Contains(Assert.ThrowsExactly<ValueError>(() => env.Transition(state, three, keys)).Message, "same leading axes");
            StringAssert.Contains(Assert.ThrowsExactly<ValueError>(() => env.Transition(state, scalar, keys)).Message, "has shape ()");
            Assert.ThrowsExactly<ValueError>(() => env.Observation(null!, null));
        }

        /// <summary>
        ///     <see cref="Jax.Vmap"/> refuses what it cannot batch with <c>TypeError</c>: another <c>FuncEnv</c>'s functions, a
        ///     function assigned over a JAX env's, and a subclass's override of a JAX env's function; the functions before the
        ///     refused one in Gymnasium's order are batched already, as a failing Python transform leaves them. A subclass that
        ///     overrides nothing batches.
        /// </summary>
        [TestMethod]
        public void ForeignFunctions_AreRefused() {
            var foreign = new TestFunctional.GenericTestFuncEnv();
            StringAssert.Contains(Assert.ThrowsExactly<TypeError>(() => foreign.Transform(Jax.Vmap)).Message, "GenericTestFuncEnv.InitialCore");

            var assigned = new PendulumFunctional();
            assigned.Observation = (state, rng, @params) => state;
            Assert.ThrowsExactly<TypeError>(() => assigned.Transform(Jax.Vmap));
            // initial and transition came first and were batched; observation stayed the assigned function.
            Assert.IsTrue(assigned.Initial.Target is IJaxVmappedFunction, "initial batched");
            Assert.IsFalse(assigned.Observation.Target is IJaxVmappedFunction, "observation left as assigned");

            var overriding = new RewardOverridingPendulum();
            StringAssert.Contains(Assert.ThrowsExactly<TypeError>(() => overriding.Transform(Jax.Vmap)).Message, "RewardOverridingPendulum.RewardCore");

            var plain = new PlainPendulum();
            plain.Transform(Jax.Vmap);
            using NDArray keys = JaxRandom.ToArray(JaxRandom.Split(JaxRandom.PrngKey(3), 2));
            using NDArray state = plain.Initial(keys);
            CollectionAssert.AreEqual(new long[] { 2, 2 }, state.shape);
        }

        /// <summary>
        ///     The transform keeps Gymnasium's attributes: <c>step_info</c> is the batched <c>transition_info</c> (an empty info
        ///     for a batch) and <c>transition_info</c> stays the single function, which the vector envs call as Gymnasium's do.
        /// </summary>
        [TestMethod]
        public void TransitionInfo_StaysSingle_StepInfoIsBatched() {
            var env = new PendulumFunctional();
            env.Transform(Jax.Vmap);
            Assert.IsTrue(env.StepInfo.Target is IJaxVmappedFunction, "step_info batched");
            Assert.IsFalse(env.TransitionInfo.Target is IJaxVmappedFunction, "transition_info single");
            using NDArray keys = JaxRandom.ToArray(JaxRandom.Split(JaxRandom.PrngKey(6), 3));
            using NDArray state = env.Initial(keys);
            using NDArray actions = np.zeros(new Shape(3, 1), np.float32);
            using NDArray next = env.Transition(state, actions, keys);
            Assert.AreEqual(0, env.StepInfo(state, actions, next).Count);
            Assert.AreEqual(0, env.StateInfo(state).Count);
        }

        /// <summary>
        ///     The vector envs' <c>FuncEnv</c> is vmapped as Gymnasium's <c>func_env</c> is (DR-134): its functions take the
        ///     batch the env holds, give the env's own results, and a function replaced on it changes the env's steps.
        /// </summary>
        [TestMethod]
        public void VectorEnvsFuncEnv_TakesBatches() {
            using var pendulum = new PendulumJaxVectorEnv(4);
            using VectorResetResult<NDArray> reset = pendulum.Reset(9);
            using (NDArray state = pendulum.State!)
            using (NDArray observations = pendulum.FuncEnv.Observation(state, null))
                Assert.AreEqual(Bits(reset.Observations), Bits(observations));

            using var cartPole = new CartPoleJaxVectorEnv(5);
            cartPole.Reset(2).Dispose();
            using NDArray before = cartPole.State!;
            using NDArray actions = np.array(new[] { 1, 0, 1, 0, 1 });
            using NDArray expected = cartPole.FuncEnv.Transition(before, actions, null);
            using (VectorStepResult<NDArray> step = cartPole.Step(actions))
                Assert.AreEqual(Bits(expected), Bits(step.Observations));

            // reward = self.func_env.reward(...): a function replaced on func_env is what the step calls.
            cartPole.FuncEnv.Reward = (state, action, next, rng, @params) => np.zeros(new Shape(state.shape[0]), np.float32);
            using (VectorStepResult<NDArray> step = cartPole.Step(actions))
                CollectionAssert.AreEqual(new double[5], step.Rewards.ToArray<double>());
        }

        /// <summary>A float32 array from bit patterns, row after row.</summary>
        /// <param name="bits">The bit patterns, uppercase hex, space-separated.</param>
        /// <param name="shape">The array's shape.</param>
        /// <returns>The array, which the caller owns.</returns>
        private static NDArray FromBits(string bits, params long[] shape) {
            float[] values = bits.Split(' ', StringSplitOptions.RemoveEmptyEntries)
                .Select(word => BitConverter.UInt32BitsToSingle(uint.Parse(word, NumberStyles.HexNumber, CultureInfo.InvariantCulture))).ToArray();
            using NDArray flat = np.array(values);
            using NDArray view = flat.reshape(new Shape(shape));
            return view.copy();
        }

        /// <summary>A float32 array's elements as their bit patterns, uppercase hex, space-separated, in C order.</summary>
        /// <param name="array">The array.</param>
        /// <returns>The text.</returns>
        private static string Bits(NDArray array) {
            Assert.AreEqual(NPTypeCode.Single, array.typecode, "a float32 array");
            return string.Join(" ", array.ToArray<float>().Select(v => BitConverter.SingleToUInt32Bits(v).ToString("X8", CultureInfo.InvariantCulture)));
        }

        /// <summary>A Pendulum whose reward is its own C# function: <see cref="Jax.Vmap"/> refuses it.</summary>
        private sealed class RewardOverridingPendulum : PendulumFunctional {
            /// <summary>A reward of zero, not Gymnasium's.</summary>
            /// <param name="state">Ignored.</param>
            /// <param name="action">Ignored.</param>
            /// <param name="nextState">Ignored.</param>
            /// <param name="rng">Ignored.</param>
            /// <param name="params">Ignored.</param>
            /// <returns>A new 0-d float32 zero.</returns>
            protected override NDArray RewardCore(NDArray state, NDArray action, NDArray nextState, object? rng, PendulumParams? @params) => NDArray.Scalar(0f);
        }

        /// <summary>A Pendulum subclass that overrides no function: <see cref="Jax.Vmap"/> batches it as the built-in class.</summary>
        private sealed class PlainPendulum : PendulumFunctional { }
    }
}
