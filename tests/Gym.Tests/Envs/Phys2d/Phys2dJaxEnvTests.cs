#nullable enable
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using Gym.Environments.Envs.Phys2d;
using Gym.Envs;
using Gym.Envs.Registration;
using Gym.Exceptions;
using Gym.Observations;
using Gym.Utils;
using Gym.Vector;
using Gym.Wrappers;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;

namespace Gym.Tests.Envs.Phys2d {
    /// <summary>
    ///     The phys2d JAX envs without Python (DR-125…DR-127): XLA's float32 sine and cosine, and the four envs' resets, steps,
    ///     keys, odd actions, errors, frames, autoresets and registration, each against what Gymnasium printed on JAX 0.12.1
    ///     (the reference CPU: AVX2 and FMA). The live parity suite holds them to Gymnasium call by call; these pin the facts
    ///     it found, as float32 bit patterns so no rounding hides a last-bit difference.
    /// </summary>
    [TestClass]
    public class Phys2dJaxEnvTests {
        /// <summary>
        ///     XLA's <c>sin</c> and <c>cos</c> (its own float32 kernels, flushing subnormals) at small, medium, large and huge
        ///     arguments, across the three range reductions (two-part and three-part Cody-Waite, Payne-Hanek): the bits
        ///     <c>jax.jit(jnp.sin)</c> and <c>jnp.cos</c> returned. A subnormal argument reads as zero; the smallest normal stays.
        /// </summary>
        /// <param name="x">The argument's float32 bit pattern.</param>
        /// <param name="sin">The bit pattern of JAX's jitted <c>sin(x)</c>.</param>
        /// <param name="cos">The bit pattern of JAX's jitted <c>cos(x)</c>.</param>
        [TestMethod]
        [DataRow(0x3F000000u, 0x3EF57744u, 0x3F60A940u, DisplayName = "0.5")]
        [DataRow(0xC0E00000u, 0xBF283046u, 0x3F40FFBDu, DisplayName = "-7")]
        [DataRow(0x3A83126Fu, 0x3A83126Eu, 0x3F7FFFF8u, DisplayName = "1e-3")]
        [DataRow(0x42C80000u, 0xBF01A12Eu, 0x3F5CC0EEu, DisplayName = "100")]
        [DataRow(0x459C4000u, 0xBF7CEB5Eu, 0x3E1E6165u, DisplayName = "5000 (three-part reduction)")]
        [DataRow(0x48927C00u, 0x3DDB4430u, 0xBF7E874Fu, DisplayName = "3e5 (Payne-Hanek)")]
        [DataRow(0x7149F2CAu, 0xBF4A89B0u, 0xBF1C9222u, DisplayName = "1e30")]
        [DataRow(0xFF7FC99Eu, 0x3E79F163u, 0x3F7841CAu, DisplayName = "-3.4e38")]
        [DataRow(0x00800000u, 0x00800000u, 0x3F800000u, DisplayName = "2^-126")]
        [DataRow(0x000116C2u, 0x00000000u, 0x3F800000u, DisplayName = "1e-40 (subnormal, flushed)")]
        public void XlaSinCos_AreXlasFloat32Results(uint x, uint sin, uint cos) {
            float value = BitConverter.UInt32BitsToSingle(x);
            Assert.AreEqual(sin.ToString("X8"), BitConverter.SingleToUInt32Bits(XlaMath.Sin(value)).ToString("X8"), "sin");
            Assert.AreEqual(cos.ToString("X8"), BitConverter.SingleToUInt32Bits(XlaMath.Cos(value)).ToString("X8"), "cos");
        }

        /// <summary>
        ///     CartPole (JAX): <c>reset(seed=0)</c> and five steps give Gymnasium's states bit for bit (XLA's fused program),
        ///     rewards of 1.0, and Gymnasium's key afterwards.
        /// </summary>
        [TestMethod]
        public void CartPole_ResetAndSteps_AreGymnasiums() {
            using var env = new CartPoleJaxEnv();
            using (ResetResult<NDArray> reset = env.Reset(0))
                Assert.AreEqual("3D0C363D BD021903 BCDF7EE7 BD1B59CD", Bits(reset.Observation));
            using (NDArray key = env.Rng)
                CollectionAssert.AreEqual(new[] { 928981903u, 3453687069u }, key.ToArray<uint>());

            string[] expected = {
                "3D099C23 3EA0E76B BCE5B5B2 BEAD9D5A",
                "3D235AC3 BCB6BB89 BD0EA21B BD62A0B8",
                "3D2186F7 3EA65DDD BD132A71 BEB7B362",
                "3D3C2558 3F2C193B BD308ED3 BF299A24",
                "3D7337A8 3EAD201D BD66D4A1 BEC44CE8",
            };
            long[] actions = { 1, 0, 1, 1, 0 };
            for (int i = 0; i < actions.Length; i++) {
                using NDArray action = NDArray.Scalar(actions[i]);
                using StepResult<NDArray> step = env.Step(action);
                Assert.AreEqual(expected[i], Bits(step.Observation), $"step {i}");
                Assert.AreEqual(1.0, step.Reward);
                Assert.IsFalse(step.Terminated);
                Assert.IsFalse(step.Truncated);
            }

            using (NDArray key = env.Rng)
                CollectionAssert.AreEqual(new[] { 2626306094u, 3398223712u }, key.ToArray<uint>());
        }

        /// <summary>
        ///     Pendulum (JAX): <c>reset(seed=0)</c> and three torques (one past the clip) give Gymnasium's observations and
        ///     float32 rewards (as float64), never ending, and Gymnasium's key afterwards.
        /// </summary>
        [TestMethod]
        public void Pendulum_ResetAndSteps_AreGymnasiums() {
            using var env = new PendulumJaxEnv();
            using (ResetResult<NDArray> reset = env.Reset(0))
                Assert.AreEqual("BF0C4CC4 3F562174 BF229F44", Bits(reset.Observation));
            Assert.AreEqual("4009A716 BF229F44", Bits(env.State!));

            (float Torque, string Observation, double Reward)[] expected = {
                (0.5f, "BF0D0473 3F55A8A9 3D896835", -4.666642189025879),
                (-2.5f, "BF113054 3F52D8B0 3EC93D71", -4.644932746887207),
                (1.0f, "BF1D2CB0 3F4A11D7 3F9493D2", -4.7419867515563965),
            };
            foreach ((float torque, string observation, double reward) in expected) {
                using NDArray action = np.array(new[] { torque });
                using StepResult<NDArray> step = env.Step(action);
                Assert.AreEqual(observation, Bits(step.Observation), $"torque {torque}");
                Assert.AreEqual(reward, step.Reward, $"torque {torque}");
                Assert.IsFalse(step.Terminated);
                Assert.IsFalse(step.Truncated);
            }

            using (NDArray key = env.Rng)
                CollectionAssert.AreEqual(new[] { 3764384500u, 1946563400u }, key.ToArray<uint>());
        }

        /// <summary>
        ///     Three CartPoles in one vector env: <c>reset(seed=0)</c> gives each its own key's state, and two steps give
        ///     Gymnasium's batch bit for bit, the last cart's <c>theta_dot</c> from XLA's scalar remainder (DR-127).
        /// </summary>
        [TestMethod]
        public void CartPoleVector_ResetAndSteps_AreGymnasiums() {
            using var env = new CartPoleJaxVectorEnv(3);
            using (VectorResetResult<NDArray> reset = env.Reset(0))
                Assert.AreEqual("BCB1FEED 3CEC0260 BC27CC9A 3D2D841D BD22152A BC7F9C5A BD171D67 3CFE0F1A BCDE6CD3 3CC30BC7 BD486E77 BC01841A", Bits(reset.Observations));

            (long[] Actions, string Observations)[] expected = {
                (new long[] { 1, 0, 1 }, "BCAD468F 3EBE790A BC19EAFE BE81CF34 BD235C59 BEB3735A BD149303 3E9FA86B BCDA8630 3EBF1D25 BD49143F BEA19881"),
                (new long[] { 0, 0, 1 }, "BC60A60E 3D03C815 BC6CFEF6 3D143245 BD4012A5 BF2F8114 BCF60EDA 3F17C946 BC9D5E24 3F38FFD4 BD62EF35 BF1F8FEB"),
            };
            foreach ((long[] actions, string observations) in expected) {
                using NDArray batch = np.array(actions);
                using VectorStepResult<NDArray> step = env.Step(batch);
                Assert.AreEqual(observations, Bits(step.Observations), $"actions {string.Join(",", actions)}");
                CollectionAssert.AreEqual(new[] { 1.0, 1.0, 1.0 }, step.Rewards.ToArray<double>());
                CollectionAssert.AreEqual(new[] { false, false, false }, step.Terminations.ToArray<bool>());
                CollectionAssert.AreEqual(new[] { false, false, false }, step.Truncations.ToArray<bool>());
            }

            using (NDArray key = env.Rng)
                CollectionAssert.AreEqual(new[] { 2027008842u, 610802124u }, key.ToArray<uint>());
        }

        /// <summary>
        ///     Two Pendulums in one vector env: Gymnasium's states, observations and rewards bit for bit (a torque past the clip
        ///     included); the metadata has no <c>autoreset_mode</c>, as Gymnasium's class has none.
        /// </summary>
        [TestMethod]
        public void PendulumVector_ResetAndSteps_AreGymnasiums() {
            using var env = new PendulumJaxVectorEnv(2);
            using (VectorResetResult<NDArray> reset = env.Reset(0))
                Assert.AreEqual("3E510A30 BF7A9BEB 3F13817C BF4AFA2E BF1C0030 BE9FC1B8", Bits(reset.Observations));
            using (NDArray state = env.State!)
                Assert.AreEqual("BFAEBF3A 3F13817C C01F1FD1 BE9FC1B8", Bits(state));

            (float[,] Torques, string Observations, string Rewards)[] expected = {
                (new[,] { { 0.5f }, { -1.0f } }, "3E4CE094 BF7AD2E5 BDAA0208 BF51EDDC BF128310 BF6B4767", "BFF2D91A C0C62906"),
                (new[,] { { 2.5f }, { 0.0f } }, "3E32D573 BF7C10D7 BF0491A0 BF5B5264 BF0409A1 BFAC94DA", "BFF09E97 C0CFE640"),
            };
            foreach ((float[,] torques, string observations, string rewards) in expected) {
                using NDArray batch = np.array(torques);
                using VectorStepResult<NDArray> step = env.Step(batch);
                Assert.AreEqual(observations, Bits(step.Observations));
                // Gym.NET's rewards are float64 (DR-08), each exactly Gymnasium's float32 value.
                Assert.AreEqual(NPTypeCode.Double, step.Rewards.typecode);
                using (NDArray asFloat32 = step.Rewards.astype(np.float32))
                    Assert.AreEqual(rewards, Bits(asFloat32));
                CollectionAssert.AreEqual(new[] { false, false }, step.Terminations.ToArray<bool>());
                CollectionAssert.AreEqual(new[] { false, false }, step.Truncations.ToArray<bool>());
            }

            Assert.IsFalse(env.Metadata.ContainsKey("autoreset_mode"));
            Assert.AreEqual(50L, env.Metadata[Metadata.RenderFpsKey]);
        }

        /// <summary>
        ///     Gymnasium's autoreset quirk (<c>self.state.at[to_reset].set(new_initials)</c>): on the step that resets the carts
        ///     which ended at the previous step, every other cart's next state is its state before the step, while its reward
        ///     and flags are the transition's; the reset cart's counter restarts.
        /// </summary>
        [TestMethod]
        public void CartPoleVector_AutoresetStep_KeepsTheOthersStates() {
            using var env = new CartPoleJaxVectorEnv(3);
            env.Reset(7).Dispose();
            // Push every cart the same way until one ends (a pole falls within a few dozen steps).
            using NDArray push = np.array(new long[] { 1, 1, 1 });
            bool[] ended;
            int steps = 0;
            do {
                using VectorStepResult<NDArray> step = env.Step(push);
                ended = step.Terminations.ToArray<bool>().Zip(step.Truncations.ToArray<bool>(), (t, u) => t || u).ToArray();
                Assert.IsTrue(++steps < 200, "a pole falls");
            } while (!ended.Any(e => e));

            using NDArray before = env.State!;
            using (VectorStepResult<NDArray> resetStep = env.Step(push)) {
                using NDArray after = env.State!;
                float[] was = before.ToArray<float>(), now = after.ToArray<float>();
                for (int cart = 0; cart < 3; cart++) {
                    if (ended[cart]) {
                        Assert.AreEqual(0, env.Steps.ToArray<int>()[cart], $"cart {cart} restarts its count");
                        Assert.IsFalse(resetStep.Terminations.ToArray<bool>()[cart], $"cart {cart} is reported live");
                    } else {
                        CollectionAssert.AreEqual(was.Skip(4 * cart).Take(4).ToArray(), now.Skip(4 * cart).Take(4).ToArray(), $"cart {cart} keeps its state");
                    }
                }

                Assert.AreEqual(Bits(after), Bits(resetStep.Observations), "the observations are the kept states");
            }
        }

        /// <summary>
        ///     Odd actions raise what JAX raises: a 0-d or empty torque <c>IndexError</c>, <c>None</c> <c>clip</c>'s
        ///     <c>ValueError</c>, a <c>(num_envs,)</c> batch of torques the 0-d row's <c>IndexError</c>; CartPole's <c>None</c>
        ///     the subtraction's <c>TypeError</c>. The key has moved by then, as in Gymnasium.
        /// </summary>
        [TestMethod]
        public void OddActions_RaiseJaxsErrors() {
            using (var pendulum = new PendulumJaxEnv()) {
                pendulum.Reset(0).Dispose();
                using NDArray scalar = NDArray.Scalar(1f);
                Assert.AreEqual("Too many indices: array is 0-dimensional, but 1 were indexed", Assert.ThrowsExactly<IndexError>(() => pendulum.Step(scalar)).Message);
                using NDArray empty = np.zeros(new Shape(0), np.float32);
                Assert.AreEqual("index is out of bounds for axis 0 with size 0", Assert.ThrowsExactly<IndexError>(() => pendulum.Step(empty)).Message);
                Assert.AreEqual("No input was provided to the clip function.", Assert.ThrowsExactly<ValueError>(() => pendulum.Step(null!)).Message);
            }

            using (var pendulums = new PendulumJaxVectorEnv(2)) {
                pendulums.Reset(0).Dispose();
                using NDArray flat = np.array(new[] { 0.5f, 1f });
                Assert.AreEqual("Too many indices: array is 0-dimensional, but 1 were indexed", Assert.ThrowsExactly<IndexError>(() => pendulums.Step(flat)).Message);
                Assert.AreEqual(1, pendulums.Steps.ToArray<int>()[0], "the failed step still counted (self.steps += 1 comes first)");
            }

            using var cartPole = new CartPoleJaxEnv();
            cartPole.Reset(0).Dispose();
            using NDArray keyBefore = cartPole.Rng;
            Assert.AreEqual("unsupported operand type(s) for -: 'NoneType' and 'float'", Assert.ThrowsExactly<TypeError>(() => cartPole.Step(null!)).Message);
            using NDArray keyAfter = cartPole.Rng;
            CollectionAssert.AreNotEqual(keyBefore.ToArray<uint>(), keyAfter.ToArray<uint>(), "the key was split before the failure");
        }

        /// <summary>
        ///     Rendering: the single envs draw <c>rgb_array</c> frames on Gymnasium's 600x400 screen; any other mode raises
        ///     <c>NotImplementedError</c>; the vector envs' <c>rgb_array</c> render raises Gymnasium's <c>TypeError</c> (its
        ///     <c>render_image</c> is not vmapped), before the first reset an <c>AttributeError</c>.
        /// </summary>
        [TestMethod]
        public void Rendering_IsRgbArrayOnly() {
            using (var cartPole = new CartPoleJaxEnv(RenderMode.RgbArray)) {
                cartPole.Reset(0).Dispose();
                using NDArray frame = ((RenderResult.Rgb)cartPole.Render()).Frame;
                CollectionAssert.AreEqual(new long[] { 400, 600, 3 }, frame.shape);
            }

            using (var pendulum = new PendulumJaxEnv(RenderMode.RgbArray)) {
                Assert.AreEqual("'PendulumJaxEnv' object has no attribute 'state'", Assert.ThrowsExactly<AttributeError>(() => pendulum.Render()).Message);
                pendulum.Reset(0).Dispose();
                using NDArray frame = ((RenderResult.Rgb)pendulum.Render()).Frame;
                CollectionAssert.AreEqual(new long[] { 400, 600, 3 }, frame.shape);
                // The 500x500 drawing sits at the origin: the screen's right 100 columns stay black.
                Assert.AreEqual(0, frame.GetByte(399, 599, 0));
                Assert.AreEqual(255, frame.GetByte(399, 0, 0), "the drawing's white background");
            }

            using (var none = new PendulumJaxEnv()) {
                none.Reset(0).Dispose();
                Assert.ThrowsExactly<NotImplementedError>(() => none.Render());
            }

            using var pendulums = new PendulumJaxVectorEnv(RenderMode.RgbArray, 2);
            Assert.AreEqual("'PendulumJaxVectorEnv' object has no attribute 'state'", Assert.ThrowsExactly<AttributeError>(() => pendulums.Render()).Message);
            pendulums.Reset(0).Dispose();
            Assert.AreEqual("Only scalar arrays can be converted to Python scalars; got arr.ndim=1", Assert.ThrowsExactly<TypeError>(() => pendulums.Render()).Message);
            using var carts = new CartPoleJaxVectorEnv(2);
            carts.Reset(0).Dispose();
            Assert.ThrowsExactly<NotImplementedError>(() => carts.Render());
        }

        /// <summary>
        ///     Complex CartPole actions compute in complex64 as Gymnasium's jit does (DR-132): from <c>reset(seed=3)</c>, a
        ///     complex128 <c>1+1j</c>, the Python scalar <c>1+1j</c> through the untyped step and <c>0.2-3j</c> give Gymnasium's
        ///     states bit for bit (only the real part of the complex64 sign reaches them), and so does a batch of three with
        ///     <c>[1+1j, 0.2-3j, 0.5+0j]</c> from <c>reset(seed=0)</c>; no warning is issued (DR-133).
        /// </summary>
        [TestMethod]
        public void ComplexActions_ComputeAsComplex64() {
            using WarningCatcher catcher = Warnings.Catch();
            using (var env = new CartPoleJaxEnv()) {
                env.Reset(3).Dispose();
                using (NDArray action = NDArray.Scalar(new Complex(1, 1)))
                using (StepResult<NDArray> step = env.Step(action))
                    CollectionAssert.AreEqual(new uint[] { 3175938394, 1038217108, 3164589463, 3190693299 }, Words(step.Observation), "complex128 1+1j");
                using (StepResult<object?> step = ((IEnv)env).Step(new Complex(1, 1)))
                    CollectionAssert.AreEqual(new uint[] { 3175346117, 1049124374, 3166415202, 3197973684 }, Words((NDArray)step.Observation!), "the Python scalar 1+1j");
                using (NDArray action = NDArray.Scalar(new Complex(0.2, -3)))
                using (StepResult<NDArray> step = env.Step(action))
                    CollectionAssert.AreEqual(new uint[] { 3173916200, 1047654697, 3169712048, 3197237990 }, Words(step.Observation), "0.2-3j");
            }

            using (var carts = new CartPoleJaxVectorEnv(3)) {
                carts.Reset(0).Dispose();
                using NDArray actions = np.array(new[] { new Complex(1, 1), new Complex(0.2, -3), new Complex(0.5, 0) });
                using VectorStepResult<NDArray> step = carts.Step(actions);
                CollectionAssert.AreEqual(new uint[] {
                    3165472399, 1044097879, 3155815166, 3183208642, 3173211225, 3174105065, 3172242179, 1028034655, 3168437808, 1023669401, 3175683135, 3166644610,
                }, Words(step.Observations), "a batch of three complex actions");
            }

            Assert.AreEqual(0, catcher.Records.Count, "no ComplexWarning (DR-133)");
        }

        /// <summary>
        ///     The params dataclasses print as Gymnasium's (CartPole's <c>polemass_length</c> is Gymnasium's <c>0.1 + 0.5</c>),
        ///     and <c>get_default_params</c> refuses an unknown field with Python's text.
        /// </summary>
        [TestMethod]
        public void Params_AreGymnasiums() {
            var cartPole = new CartPoleFunctional();
            Assert.AreEqual("CartPoleParams(gravity=9.8, masscart=1.0, masspole=0.1, total_mass=1.1, length=0.5, polemass_length=0.6, force_mag=10.0, tau=0.02, "
                            + "theta_threshold_radians=0.20943951023931953, x_threshold=2.4, x_init=0.05, sutton_barto_reward=False, screen_width=600, screen_height=400)",
                cartPole.GetDefaultParams().ToString());
            StringAssert.StartsWith(cartPole.GetDefaultParams(new Dictionary<string, object?> { ["gravity"] = 9.0 }).ToString(), "CartPoleParams(gravity=9.0, masscart=1.0,");
            Assert.AreEqual("CartPoleParams.__init__() got an unexpected keyword argument 'mass'",
                Assert.ThrowsExactly<TypeError>(() => cartPole.GetDefaultParams(new Dictionary<string, object?> { ["mass"] = 1.0 })).Message);
            Assert.AreEqual("PendulumParams(max_speed=8.0, dt=0.05, g=10.0, m=1.0, l=1.0, high_x=3.141592653589793, high_y=1.0, screen_dim=500)",
                new PendulumFunctional().GetDefaultParams().ToString());
        }

        /// <summary>
        ///     The three ids register as Gymnasium registers them: no passive checker (make's stack is
        ///     <c>TimeLimit(OrderEnforcing(env))</c>), Gymnasium's step limits and thresholds, and the JAX vector envs as the
        ///     vectorized entry points, built by <c>MakeVec</c> with the spec's step limit.
        /// </summary>
        [TestMethod]
        public void Registration_IsGymnasiums() {
            EnvSpec cartPole = Spec(global::Gym.Gymnasium.Envs.Phys2dCartPoleV1);
            Assert.AreEqual(500L, cartPole.MaxEpisodeSteps);
            Assert.AreEqual(475.0, cartPole.RewardThreshold);
            Assert.IsTrue(cartPole.DisableEnvChecker);
            Assert.AreEqual(typeof(CartPoleJaxVectorEnv), cartPole.VectorEntryPoint);
            Assert.AreEqual(195.0, Spec(global::Gym.Gymnasium.Envs.Phys2dCartPoleV0).RewardThreshold);
            Assert.IsNull(Spec(global::Gym.Gymnasium.Envs.Phys2dPendulumV0).RewardThreshold);

            using (IEnv env = Make(global::Gym.Gymnasium.Envs.Phys2dPendulumV0)) {
                // Type checks by pattern: the analyzer reads the generic IsInstanceOfType's return as a new disposable.
                Assert.IsTrue(env is TimeLimit<NDArray, NDArray>, "TimeLimit outermost");
                Assert.IsTrue(((IWrapper)env).Env is OrderEnforcing<NDArray, NDArray>, "OrderEnforcing next, no PassiveEnvChecker");
                Assert.IsTrue(env.Unwrapped is PendulumJaxEnv, "the env class");
            }

            using (IVectorEnv carts = MakeVec(global::Gym.Gymnasium.Envs.Phys2dCartPoleV1, 4)) {
                var unwrapped = (CartPoleJaxVectorEnv)carts.Unwrapped;
                Assert.AreEqual(500L, unwrapped.TimeLimit);
                Assert.AreEqual(4, unwrapped.NumEnvs);
            }

            using IVectorEnv pendulums = MakeVec(global::Gym.Gymnasium.Envs.Phys2dPendulumV0, 2);
            Assert.AreEqual(200L, ((PendulumJaxVectorEnv)pendulums.Unwrapped).TimeLimit);
        }

        /// <summary>
        ///     Every reset and step replaces the key: the env releases the one it replaced, while the copies <c>Rng</c> handed
        ///     out stay the caller's and keep their values; disposing twice is harmless.
        /// </summary>
        [TestMethod]
        public void ReplacedKeys_AreReleased_CopiesStayTheCallers() {
            var env = new PendulumJaxVectorEnv(2);
            using NDArray copy = env.Rng;
            uint[] values = copy.ToArray<uint>();
            env.Reset(3).Dispose();
            using (NDArray torques = np.array(new[,] { { 0.1f }, { 0.2f } }))
                env.Step(torques).Dispose();
            CollectionAssert.AreEqual(values, copy.ToArray<uint>(), "the caller's copy is untouched");
            env.Dispose();
            env.Dispose();

            var single = new CartPoleJaxEnv();
            single.Reset(3).Dispose();
            single.Dispose();
            single.Dispose();
        }

        /// <summary>A float32 array's elements as their bit patterns, as unsigned words in C order (for lists copied from Python's <c>struct</c> output).</summary>
        /// <param name="array">The float32 array.</param>
        /// <returns>The words.</returns>
        private static uint[] Words(NDArray array) {
            Assert.AreEqual(NPTypeCode.Single, array.typecode, "a float32 array");
            return array.ToArray<float>().Select(BitConverter.SingleToUInt32Bits).ToArray();
        }

        /// <summary>A float32 array's elements as their bit patterns, uppercase hex, space-separated, in C order.</summary>
        /// <param name="array">The array.</param>
        /// <returns>The text.</returns>
        private static string Bits(NDArray array) {
            Assert.AreEqual(NPTypeCode.Single, array.typecode, "a float32 array");
            return string.Join(" ", array.ToArray<float>().Select(v => BitConverter.SingleToUInt32Bits(v).ToString("X8", CultureInfo.InvariantCulture)));
        }
    }
}
