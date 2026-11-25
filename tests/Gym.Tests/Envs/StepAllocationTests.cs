#nullable enable
using System;
using Gym.Environments.Envs.Box2D;
using Gym.Environments.Envs.Classic;
using Gym.Envs;
using Gym.Observations;
using Gym.Spaces;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;

namespace Gym.Tests.Envs {
    /// <summary>
    ///     Budgets for the managed bytes a step allocates, so the per-step allocation work of design round 44 (DR-144…DR-147)
    ///     cannot regress unseen: the action sampler every benchmark step calls, and the env steps that allocated the most in the
    ///     README's Performance table (CarRacing, BipedalWalker, Pendulum).
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     Each count is <see cref="GC.GetAllocatedBytesForCurrentThread"/> around the measured calls only (resets excluded),
    ///     after a warm-up, so the JIT's first calls and lazily built tables stay out. NumSharp keeps array data in unmanaged
    ///     memory, which the counter does not see; the table's figures count the same way.
    ///     </para>
    ///     <para>
    ///     Each budget sits several times above what the work measured (net10.0, Release, 2026-11-24) and far below the figure
    ///     before it, so a runtime's or NumSharp's small differences pass, while a per-step buffer brought back (a new
    ///     1000×800 surface, an island's arrays, a ray cast's node stack, the sampler's NumSharp temporaries) fails.
    ///     </para>
    /// </remarks>
    [TestClass]
    public class StepAllocationTests {
        /// <summary>
        ///     <see cref="Box.Sample()"/> of a float32 action box allocates little beyond the array it returns (DR-146): measured
        ///     528 bytes a call, 10,336 before.
        /// </summary>
        [TestMethod]
        public void BoxSample_AllocatesLittleBeyondItsResult() {
            using var box = new Box(-1.0, 1.0, new Shape(4), np.float32);
            box.Seed(0);
            for (int i = 0; i < 200; i++)
                box.Sample().Dispose();
            long before = GC.GetAllocatedBytesForCurrentThread();
            const int calls = 2000;
            for (int i = 0; i < calls; i++)
                box.Sample().Dispose();
            long perCall = (GC.GetAllocatedBytesForCurrentThread() - before) / calls;
            Assert.IsTrue(perCall <= 2_048, $"Box.Sample allocated {perCall} bytes a call (budget 2,048; measured 528, 10,336 before round 44).");
        }

        /// <summary>Pendulum's own step stays within its budget: measured 704 bytes, its observation and its info.</summary>
        [TestMethod]
        public void PendulumStep_StaysWithinBudget() {
            using var env = new PendulumEnv();
            using NDArray torque = np.array(new[] { 0.5f });
            long perStep = BytesPerStep(env, torque, warm: 200, steps: 2000);
            Assert.IsTrue(perStep <= 2_048, $"PendulumEnv.Step allocated {perStep} bytes a step (budget 2,048; measured 704).");
        }

        /// <summary>
        ///     BipedalWalker's own step stays within its budget: measured about 1.3 KB, where the lidar's ray casts and the world's
        ///     islands allocated 23.5 KB before round 44 (Box2D's scratch now lives on the stack and in the world).
        /// </summary>
        [TestMethod]
        public void BipedalWalkerStep_StaysWithinBudget() {
            using var env = new BipedalWalkerEnv();
            using NDArray motors = np.array(new[] { 0.3f, -0.2f, 0.1f, -0.4f });
            long perStep = BytesPerStep(env, motors, warm: 100, steps: 1000);
            Assert.IsTrue(perStep <= 8_192, $"BipedalWalkerEnv.Step allocated {perStep} bytes a step (budget 8,192; measured about 1,300, 23,520 before round 44).");
        }

        /// <summary>
        ///     CarRacing's own step, which renders its observation, stays within its budget: measured about 8.8 KB, where the
        ///     flipped 1000×800 frame alone was 3.2 MB before DR-144 (3.55 MB a step in all).
        /// </summary>
        [TestMethod]
        public void CarRacingStep_StaysWithinBudget() {
            using var env = new CarRacingEnv();
            using NDArray gas = np.array(new[] { 0f, 0.2f, 0f });
            long perStep = BytesPerStep(env, gas, warm: 20, steps: 150);
            Assert.IsTrue(perStep <= 65_536, $"CarRacingEnv.Step allocated {perStep} bytes a step (budget 65,536; measured about 8,800, 3,548,734 before round 44).");
        }

        /// <summary>
        ///     The mean managed bytes one step of <paramref name="env"/> allocates on this thread, the observation released, over
        ///     <paramref name="steps"/> steps after <paramref name="warm"/> unmeasured ones; an episode's end resets outside the
        ///     count.
        /// </summary>
        /// <param name="env">The env, freshly built; reset here with seed 0.</param>
        /// <param name="action">The action every step takes; read, never kept.</param>
        /// <param name="warm">Steps run before counting.</param>
        /// <param name="steps">Steps counted.</param>
        /// <returns>Bytes a step.</returns>
        private static long BytesPerStep(Env<NDArray, NDArray> env, NDArray action, int warm, int steps) {
            env.Reset(0).Observation.Dispose();
            long counted = 0;
            for (int i = 0; i < warm + steps; i++) {
                long before = GC.GetAllocatedBytesForCurrentThread();
                StepResult<NDArray> step = env.Step(action);
                step.Observation.Dispose();
                long after = GC.GetAllocatedBytesForCurrentThread();
                if (i >= warm)
                    counted += after - before;
                if (step.Terminated || step.Truncated)
                    env.Reset().Observation.Dispose();
            }

            return counted / steps;
        }
    }
}
