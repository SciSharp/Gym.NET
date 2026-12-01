#nullable enable
using System;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Gym.Envs;
using Gym.Environments;
using Gym.Rendering.Avalonia;
using Gym.Rendering.WinForm;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp;

namespace Gym.Tests.Rendering {
    /// <summary>
    ///     Pins DR-154: the user's X closes a human-mode window (input off), the env keeps stepping, its later frames are
    ///     dropped without an error, and closing the viewer afterwards does nothing, least of all on the caller's thread.
    ///     Issue #22's second half was the opposite: on 1.0.0 the next step threw <c>InvalidAsynchronousStateException</c>
    ///     and the env's disposal ran the WinForms viewer's <see cref="Application.ExitThread"/> on the app's own UI thread,
    ///     ending its message loop. The X is clicked as a user clicks it, a <c>WM_CLOSE</c> posted to the window. Every cell
    ///     opens a window, so each ends in <c>WinFormEnv</c> or <c>AvaloniaEnv</c> and the headless gate leaves them out.
    /// </summary>
    [TestClass]
    public class ViewerUserCloseTests {
        /// <summary>Win32's <c>WM_CLOSE</c>: what a window's X sends it.</summary>
        private const uint WmClose = 0x0010;

        /// <summary>Win32's <c>PostMessage</c>: queues a message to a window's thread and returns at once.</summary>
        /// <param name="window">The window's handle.</param>
        /// <param name="message">The message.</param>
        /// <param name="wParam">The message's first parameter.</param>
        /// <param name="lParam">The message's second parameter.</param>
        /// <returns>Whether the message was queued.</returns>
        [DllImport("user32.dll", SetLastError = true)]
        private static extern bool PostMessage(IntPtr window, uint message, IntPtr wParam, IntPtr lParam);

        /// <summary>A 3×4 frame of zeros; the caller disposes it.</summary>
        /// <returns>The frame.</returns>
        private static NDArray Frame() => np.zeros(new Shape(3, 4, 3), np.uint8);

        /// <summary>
        ///     Runs <paramref name="scenario"/> on a new STA thread that runs its own WinForms message loop, from the shown event
        ///     of a small form, as an app's button handler would, then checks that the loop is still running afterwards: a
        ///     timer started after the scenario must tick, and only then does the form close.
        /// </summary>
        /// <param name="scenario">What the app's UI thread does; its assertions fail the test.</param>
        /// <exception cref="AssertFailedException">Thrown when the scenario failed, or the loop ended before the timer ticked.</exception>
        private static void RunOnAppUiThread(Action scenario) {
            Exception? failure = null;
            bool loopAlive = false;
            var thread = new Thread(() => {
                // A small form out of the way: it is the app whose loop must survive, nothing to look at.
                using var app = new Form {
                    Text = "the app", ShowInTaskbar = false, StartPosition = FormStartPosition.Manual,
                    Location = new System.Drawing.Point(0, 0), Size = new System.Drawing.Size(160, 80),
                };
                app.Shown += (_, _) => {
                    try {
                        scenario();
                    } catch (Exception e) {
                        failure = e;
                    }

                    // A timer, not a queued callback: Application.ExitThread on this thread (the bug) asks the loop to quit,
                    // and Windows hands the quit over only after the messages already posted, so a callback queued here
                    // would still run; a timer's tick comes after the quit, so it never comes to a loop that is ending.
                    var timer = new System.Windows.Forms.Timer { Interval = 300 };
                    timer.Tick += (_, _) => {
                        timer.Stop();
                        loopAlive = true;
                        app.Close();
                    };
                    timer.Start();
                };
                Application.Run(app);
            });
            thread.SetApartmentState(ApartmentState.STA);
            thread.Start();
            Assert.IsTrue(thread.Join(60_000), "the app's UI thread did not finish within a minute");
            if (failure is not null)
                throw new AssertFailedException($"the scenario failed: {failure}", failure);
            Assert.IsTrue(loopAlive, "the app's message loop ended: a close ran Application.ExitThread on the app's own thread");
        }

        /// <summary>Clicks the window's X as a user does: posts <c>WM_CLOSE</c> to it, from the test's thread.</summary>
        /// <param name="window">The window's handle.</param>
        private static void ClickX(IntPtr window) =>
            Assert.IsTrue(PostMessage(window, WmClose, IntPtr.Zero, IntPtr.Zero), $"PostMessage failed: {Marshal.GetLastWin32Error()}");

        /// <summary>
        ///     The WinForms window after the user's X: a frame is dropped, the async render is already complete, and closing it,
        ///     synchronously or not, does nothing, on the app's own UI thread, whose message loop survives; opens a window.
        /// </summary>
        [TestMethod]
        public void WinFormViewer_UserClose_DropsFramesAndKeepsTheAppsLoop_WinFormEnv() {
            RunOnAppUiThread(() => {
                var viewer = (WinFormEnvViewer)WinFormEnvViewer.Factory(4, 3, "user close");
                using var closed = new ManualResetEventSlim();
                viewer.FormClosed += (_, _) => closed.Set();
                using (NDArray frame = Frame())
                    viewer.Render(frame);
                // The handle is the form's: read it on the form's thread.
                ClickX((IntPtr)viewer.Invoke(new Func<IntPtr>(() => viewer.Handle)));
                Assert.IsTrue(closed.Wait(10_000), "the window did not close on WM_CLOSE");

                using (NDArray frame = Frame()) {
                    viewer.Render(frame);
                    Assert.IsTrue(viewer.RenderAsync(frame).IsCompletedSuccessfully, "a closed window's async render is done at once");
                }

                ((IEnvViewer)viewer).Close();
                Assert.IsTrue(viewer.CloseAsync().IsCompletedSuccessfully, "a closed window's async close is done at once");
            });
        }

        /// <summary>
        ///     Issue #22 itself: CartPole in human mode, stepped on an app's UI thread, keeps stepping while and after the user
        ///     closes its window with the X, and disposes without an error and without ending the app's message loop; opens a
        ///     window.
        /// </summary>
        [TestMethod]
        public void HumanCartPole_UserClosesTheWindow_KeepsSteppingAndDisposes_WinFormEnv() {
            RunOnAppUiThread(() => {
                WinFormEnvViewer? viewer = null;
                EnvViewerFactory opening = (width, height, title) => viewer = (WinFormEnvViewer)WinFormEnvViewer.Factory(width, height, title);
                // Qualified: inside Gym.Tests, Gymnasium alone names the mirrored tests' namespace (DR-06).
                using Env<NDArray, NDArray> env = Gym.Gymnasium.Make<NDArray, NDArray>("CartPole-v1", RenderMode.Human, opening);
                (NDArray observation, Info info) = env.Reset(seed: 0);
                observation.Dispose();
                Assert.IsNotNull(viewer, "the first human render opened the window");
                using var closed = new ManualResetEventSlim();
                viewer.FormClosed += (_, _) => closed.Set();
                // The X while frames are flowing, as the report's user clicked it: the close lands while a step's frame is
                // on its way to the window's thread (1.0.0: that step threw InvalidAsynchronousStateException).
                ClickX((IntPtr)viewer.Invoke(new Func<IntPtr>(() => viewer.Handle)));
                for (int step = 0; step < 60; step++) {
                    using NDArray action = np.array(step % 2L);
                    (observation, double reward, bool terminated, bool truncated, info) = env.Step(action);
                    observation.Dispose();
                    if (terminated || truncated) {
                        (observation, info) = env.Reset();
                        observation.Dispose();
                    }
                }

                Assert.IsTrue(closed.Wait(10_000), "the window did not close on WM_CLOSE");
                // The env's disposal closes the viewer, which is already closed: nothing may run on this thread (1.0.0: its
                // Application.ExitThread ended this loop, which the runner's timer then never sees tick).
            });
        }

        /// <summary>
        ///     The Avalonia window after the user's X: a frame is dropped, both renders complete, and the close does nothing;
        ///     opens a window. Windows only: the X is a <c>WM_CLOSE</c>.
        /// </summary>
        [TestMethod]
        public async Task AvaloniaViewer_UserClose_DropsFrames_AvaloniaEnv() {
            if (!OperatingSystem.IsWindows())
                Assert.Inconclusive("The user's X is posted as WM_CLOSE, a Windows message.");
            var viewer = (AvaloniaEnvViewer)AvaloniaEnvViewer.Factory(4, 3, "user close");
            using var closed = new ManualResetEventSlim();
            IntPtr handle = Avalonia.Threading.Dispatcher.UIThread.Invoke(() => {
                viewer.Closed += (_, _) => closed.Set();
                return viewer.TryGetPlatformHandle()!.Handle;
            });
            using (NDArray frame = Frame())
                viewer.Render(frame);
            ClickX(handle);
            Assert.IsTrue(closed.Wait(10_000), "the window did not close on WM_CLOSE");

            using (NDArray frame = Frame()) {
                viewer.Render(frame);
                await viewer.RenderAsync(frame);
            }

            ((IEnvViewer)viewer).Close();
            await viewer.CloseAsync();
        }
    }
}
