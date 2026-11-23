#nullable enable
using System;
using System.Collections.Generic;
using System.Linq;
using Gym.Environments;
using Gym.Envs.Registration;
using Gym.Utils;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;

namespace Gym.Tests.Envs.Registration {
    /// <summary>
    ///     Pins DR-124: the 19 ids Gymnasium registers only to refuse them (the MuJoCo v2 and v3 ids, moved to
    ///     gymnasium-robotics, and the two shimmy ids) are registered as Gymnasium registers them, so <c>make</c> warns and
    ///     raises Gymnasium's <c>ImportError</c>, and their specs print Gymnasium's function names.
    /// </summary>
    /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/__init__.py#L195">gymnasium/envs/__init__.py</see>.</remarks>
    [TestClass]
    public class RefusingIdsTests {
        /// <summary>The 17 MuJoCo v2 and v3 ids, in Gymnasium's registration order.</summary>
        internal static readonly string[] MujocoIds = {
            "Reacher-v2", "Pusher-v2", "InvertedPendulum-v2", "InvertedDoublePendulum-v2", "HalfCheetah-v2", "HalfCheetah-v3",
            "Hopper-v2", "Hopper-v3", "Swimmer-v2", "Swimmer-v3", "Walker2d-v2", "Walker2d-v3", "Ant-v2", "Ant-v3",
            "Humanoid-v2", "Humanoid-v3", "HumanoidStandup-v2",
        };

        /// <summary>The two shimmy ids, registered last.</summary>
        internal static readonly string[] ShimmyIds = { "GymV21Environment-v0", "GymV26Environment-v0" };

        /// <summary>Gymnasium's <c>ImportError</c> message for the MuJoCo ids.</summary>
        private const string MujocoMessage = "The mujoco v2 and v3 based environments have been moved to the gymnasium-robotics project (https://github.com/Farama-Foundation/gymnasium-robotics).";

        /// <summary>Gymnasium's <c>ImportError</c> message for the shimmy ids.</summary>
        private const string ShimmyMessage = "To use the gym compatibility environments, run `pip install \"shimmy[gym-v21]\"` or `pip install \"shimmy[gym-v26]\"`";

        /// <summary>
        ///     All 19 are registered with function entry points named as Gymnasium's; the 17 MuJoCo ids share one delegate and
        ///     the two shimmy ids another, as Python's ids share one function object each; each v2 and v3 id sits right before
        ///     its family's newer versions, and the shimmy ids come after every MuJoCo id.
        /// </summary>
        [TestMethod]
        public void All19_AreRegistered_WithGymnasiumsFunctions() {
            GymEnvironments.Register();
            AssertSharedFunction(MujocoIds, "_raise_mujoco_py_error");
            AssertSharedFunction(ShimmyIds, "_raise_shimmy_error");

            List<string> order = EnvRegistry.Registry.Keys.ToList();
            foreach (string id in MujocoIds) {
                string name = id.Substring(0, id.LastIndexOf("-v", StringComparison.Ordinal));
                int newest = order.IndexOf(name + "-v4");
                Assert.IsTrue(order.IndexOf(id) >= 0 && order.IndexOf(id) < newest, $"{id} is registered before {name}-v4");
            }

            Assert.AreEqual(order.IndexOf("GymV21Environment-v0") + 1, order.IndexOf("GymV26Environment-v0"));
            Assert.IsTrue(order.IndexOf("GymV21Environment-v0") > order.IndexOf("HumanoidStandup-v5"), "the shimmy ids come after the MuJoCo ids");
        }

        /// <summary>
        ///     <c>make</c> of a MuJoCo v2 or v3 id warns, as Gymnasium's does, that the id is out of date (v5 is the newest of
        ///     every family), then raises Gymnasium's <c>ImportError</c>, keyword arguments or not.
        /// </summary>
        [TestMethod]
        public void Make_MujocoIds_WarnThenRaiseGymnasiumsImportError() {
            GymEnvironments.Register();
            foreach (string id in MujocoIds) {
                using WarningCatcher catcher = Warnings.Catch();
                ImportError e = Assert.ThrowsExactly<ImportError>(() => global::Gym.Gymnasium.Make(id));
                Assert.AreEqual(MujocoMessage, e.Message, id);
                Assert.AreEqual(1, catcher.Records.Count, $"{id}: one warning");
                Assert.AreEqual($"\u001b[33mWARN: The environment {id} is out of date. You should consider upgrading to version `v5`.\u001b[0m", catcher.Records[0].Message, id);
            }

            // The function ignores whatever make passes it, as Python's *args, **kwargs do.
            using (Warnings.Catch())
                Assert.AreEqual(MujocoMessage, Assert.ThrowsExactly<ImportError>(() => global::Gym.Gymnasium.Make("Ant-v3", "rgb_array", kwargs: new { frame_skip = 3 })).Message);
        }

        /// <summary><c>make</c> of a shimmy id raises Gymnasium's <c>ImportError</c> without a warning (no newer version exists).</summary>
        [TestMethod]
        public void Make_ShimmyIds_RaiseGymnasiumsImportError() {
            GymEnvironments.Register();
            foreach (string id in ShimmyIds) {
                using WarningCatcher catcher = Warnings.Catch();
                Assert.AreEqual(ShimmyMessage, Assert.ThrowsExactly<ImportError>(() => global::Gym.Gymnasium.Make(id)).Message, id);
                Assert.AreEqual(0, catcher.Records.Count, id);
            }
        }

        /// <summary>
        ///     <c>spec(id)</c> answers for each: Gymnasium's defaults (no step limit, no threshold, the checker on), and an entry
        ///     point printed as Python prints a function, <c>&lt;function _raise_mujoco_py_error at 0x...&gt;</c>.
        /// </summary>
        [TestMethod]
        public void Spec_PrintsGymnasiumsFunction() {
            GymEnvironments.Register();
            foreach (string id in MujocoIds.Concat(ShimmyIds)) {
                EnvSpec spec = global::Gym.Gymnasium.Spec(id);
                Assert.IsNull(spec.MaxEpisodeSteps, id);
                Assert.IsNull(spec.RewardThreshold, id);
                Assert.IsFalse(spec.DisableEnvChecker, id);
                string function = id.StartsWith("GymV", StringComparison.Ordinal) ? "_raise_shimmy_error" : "_raise_mujoco_py_error";
                StringAssert.Contains(spec.ToString(), $"entry_point=<function {function} at 0x", id);
            }
        }

        /// <summary>Checks that every id's entry point is one shared <see cref="EnvCreator"/> over the named method.</summary>
        /// <param name="ids">The ids.</param>
        /// <param name="methodName">Gymnasium's function name, which the method carries.</param>
        /// <exception cref="AssertFailedException">Thrown when an id is missing, its entry point is another kind, or the delegates differ.</exception>
        private static void AssertSharedFunction(IEnumerable<string> ids, string methodName) {
            object? first = null;
            foreach (string id in ids) {
                Assert.IsTrue(EnvRegistry.Registry.TryGetValue(id, out EnvSpec? spec), $"{id} is registered");
                Assert.IsInstanceOfType<EnvCreator>(spec!.EntryPoint, id);
                Assert.AreEqual(methodName, ((Delegate)spec.EntryPoint!).Method.Name, id);
                first ??= spec.EntryPoint;
                Assert.AreSame(first, spec.EntryPoint, $"{id} shares the delegate");
            }
        }
    }
}
