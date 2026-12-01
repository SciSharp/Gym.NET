using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Markup.Xaml;
using Avalonia.Media.Imaging;
using Avalonia.Threading;
using Gym.Environments;
using NumSharp;
using AVImage = Avalonia.Controls.Image;
using Size = Avalonia.Size;
using Point = Avalonia.Point;

namespace Gym.Rendering.Avalonia {
    /// <summary>
    ///     An Avalonia window that shows an env's frames, and once <see cref="BeginInput"/> runs, reports the keyboard, its
    ///     close button and the user's resizes as <see cref="IInteractiveEnvViewer"/> input, so <c>Gym.Utils.Play</c> can
    ///     play an env in it.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     Keys are reported by the keyboard layout's key (<see cref="KeyEventArgs.Key"/>), as SDL keycodes
    ///     (<see cref="KeyCode"/>), the way pygame reports them (DR-47): the key labeled A gives <c>K_a</c> on any layout, so
    ///     a <c>keys_to_action</c> written with <c>ord("a")</c> fires on the key bearing A, as in Gymnasium. Avalonia's key is
    ///     the platform's virtual key, which follows the layout for letters; where a layout types another character
    ///     unshifted than its virtual key names (AZERTY's digit row types <c>&amp;</c>, <c>é</c>, ...), SDL reports that
    ///     character and this viewer the virtual key (<c>K_1</c>), and the keypad's Enter is the main Enter (Avalonia's key
    ///     does not tell them apart). A held key reports one press, not the system's auto-repeat, as pygame's default (no
    ///     <c>key.set_repeat</c>). Keys without an SDL keycode in <see cref="KeyCode"/> are not reported. Resizes are
    ///     reported in physical pixels, the frame's unit, and so is the mouse (DR-70: its buttons, moves and wheel, for a
    ///     MuJoCo env's camera controls; DR-99: the unit the window is opened in).
    ///     </para>
    ///     <para>
    ///     One screen pixel per frame pixel at any display scaling (DR-99): the client area is the frame's size in physical
    ///     pixels (its size in device-independent pixels divided by the monitor's scale, refitted when the window moves to
    ///     a monitor of another scale), and the frame is drawn unscaled from the top-left corner without interpolation, so
    ///     the screen holds the frame's own bytes. On a scaled display the window looks smaller than a scaled app's.
    ///     </para>
    ///     <para>
    ///     Before <see cref="BeginInput"/> nothing changes: the close button closes the window, as it always has for the
    ///     human-mode windows of envs. The env keeps stepping after that, its later frames are dropped without an error, and
    ///     <see cref="IEnvViewer.Close"/> then does nothing (DR-154), as with the Windows Forms viewer.
    ///     </para>
    ///     <para>
    ///     It renders both ways the viewer contract offers (DR-85): <see cref="Render"/> waits for the UI thread to take the
    ///     frame, <see cref="RenderAsync"/> awaits it. Closing through the contract (<see cref="IEnvViewer.Close"/>) hides the
    ///     window; footgun: <see cref="Window.Close()"/>, which a variable typed <c>AvaloniaEnvViewer</c> calls as
    ///     <c>viewer.Close()</c>, is Avalonia's own and destroys it instead.
    ///     </para>
    /// </remarks>
    public class AvaloniaEnvViewer : Window, IInteractiveEnvViewer, IAsyncEnvViewer {

        /// <summary>Set once the window has opened (<see cref="OnOpened"/>).</summary>
        private readonly ManualResetEventSlim ReadyResetEvent = new ManualResetEventSlim();

        /// <summary>Signals that the UI thread has taken a frame <see cref="Render"/> handed to it, so the caller may go on.</summary>
        private readonly ManualResetEventSlim RenderResetEvent = new ManualResetEventSlim();

        /// <summary>The input reported since the last <see cref="TakeInput"/>, filled on the UI thread.</summary>
        private readonly ConcurrentQueue<ViewerInput> _input = new ConcurrentQueue<ViewerInput>();

        /// <summary>The keys held now, so the system's auto-repeat reports no second press (UI thread only).</summary>
        private readonly HashSet<Key> _held = new HashSet<Key>();

        /// <summary>Whether input is reported (<see cref="BeginInput"/> ran); read on the UI thread, set on any.</summary>
        private volatile bool _inputEnabled;

        /// <summary>
        ///     Set once the window has closed (<see cref="OnClosed"/>), by the user's X with input off or by Avalonia: later
        ///     frames are dropped and a close does nothing (DR-154), as the Windows Forms viewer does, instead of drawing into
        ///     and hiding a window that is gone. A close through the contract only hides the window, so it never sets this.
        /// </summary>
        private volatile bool _closed;

        /// <summary>
        ///     The client size the window keeps, in physical pixels: the frame size it was opened for, then the size of each
        ///     frame shown, so a move to a monitor of another scale refits it (<see cref="FitClientToFrame"/>). UI thread only.
        /// </summary>
        private int _frameWidth, _frameHeight;

        /// <summary>The last frame shown as BGRA, kept to redraw it at a new scale; <see langword="null"/> before the first frame. UI thread only.</summary>
        private byte[] _shownBgra;

        /// <summary>The image control the frames are shown in, created with the first frame. UI thread only.</summary>
        private AVImage _image;

        /// <summary>
        ///     A window with the XAML's defaults (the designer's size, the title <c>Gym.Rendering.Avalonia</c>); create it on
        ///     Avalonia's UI thread. Envs get theirs through <see cref="Factory"/> instead.
        /// </summary>
        public AvaloniaEnvViewer() {
            InitializeComponent();
            // a move to a monitor of another scale refits the client area and redraws the frame for it (DR-99)
            ScalingChanged += (_, _) => {
                FitClientToFrame();
                if (_shownBgra != null)
                    ShowFrame(_shownBgra, _frameWidth, _frameHeight);
            };
        }

        /// <summary>A window of a frame's size; create it on Avalonia's UI thread, as <see cref="Factory"/> does.</summary>
        /// <param name="width">The width in physical pixels, the frame's width (DR-99).</param>
        /// <param name="height">The height in physical pixels, the frame's height.</param>
        /// <param name="title">The title, or <see langword="null"/> for none.</param>
        public AvaloniaEnvViewer(int width, int height, string title) : this() {
            _frameWidth = width;
            _frameHeight = height;
            FitClientToFrame();
            Title = title;
        }

        /// <summary>
        ///     Sizes the client area to the frame's size in physical pixels: its size in device-independent pixels is the
        ///     frame's divided by the window's current scale (DR-99). A window without a frame size (the designer's) keeps
        ///     its own size.
        /// </summary>
        private void FitClientToFrame() {
            if (_frameWidth <= 0 || _frameHeight <= 0)
                return;
            double scaling = RenderScaling;
            Width = _frameWidth / scaling;
            Height = _frameHeight / scaling;
        }

        /// <summary>Loads the XAML that declares the window.</summary>
        private void InitializeComponent() {
            AvaloniaXamlLoader.Load(this);
        }

        /// <summary>
        ///     Closes the window as <see cref="IEnvViewer.Close"/> does (it is hidden, not destroyed: the Avalonia app is
        ///     shared by every viewer of the process). From another thread the close is posted to the UI thread and this
        ///     returns at once.
        /// </summary>
        public void Dispose() {
            //invoke if required
            if (!Dispatcher.UIThread.CheckAccess()) {
                Dispatcher.UIThread.InvokeAsync(Dispose, DispatcherPriority.MaxValue);
                return;
            }

            Hide();
        }

        /// <summary>
        ///     The factory envs open this window with (DR-20, DR-85): <see cref="StaticAvaloniaApp.Open"/>, which starts the
        ///     shared Avalonia application on its own UI thread the first time and returns once the window is shown.
        /// </summary>
        public static EnvViewerFactory Factory => StaticAvaloniaApp.Open;

        /// <summary>
        ///     Shows a frame, replacing the previous one; the frame stays the caller's (its pixels are copied first). From
        ///     another thread it waits up to 4 seconds for the UI thread to take the frame. Once the user has closed the window
        ///     the frame is dropped and this returns at once (DR-154).
        /// </summary>
        /// <param name="frame">The frame, <c>(H, W, 3)</c>; another dtype is cast to uint8.</param>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="frame"/> is <see langword="null"/>.</exception>
        /// <exception cref="ArgumentException">Thrown for a frame that is not <c>(H, W, 3)</c>, closed window or not.</exception>
        /// <exception cref="TimeoutException">Thrown when the UI thread did not take the frame within 4 seconds (<c>Rendering timed out.</c>).</exception>
        public void Render(NDArray frame) {
            // copied on the caller's thread, so the caller may reuse the frame however the UI thread is scheduled
            byte[] bgra = ViewerFrames.ToBgra(frame, out int width, out int height);
            // The window was closed: the env keeps stepping and the frame is dropped (DR-154).
            if (_closed)
                return;
            if (Dispatcher.UIThread.CheckAccess()) {
                ShowFrameUnlessClosed(bgra, width, height);
            } else {
                RenderResetEvent.Reset();
                Dispatcher.UIThread.InvokeAsync(() => {
                    ShowFrameUnlessClosed(bgra, width, height);
                    RenderResetEvent.Set();
                }, DispatcherPriority.MaxValue);
                // The synchronous path (DR-85) waits on an event, not a task: the UI thread never waits on this one, so the
                // two cannot deadlock, and a stalled UI is reported instead of hanging the env.
                if (!RenderResetEvent.Wait(4_000))
                    throw new TimeoutException("Rendering timed out.");
            }
        }

        /// <summary>
        ///     Shows a frame without blocking (DR-85): the frame's pixels are copied on the caller's thread, then handed to the
        ///     UI thread, and the task completes once the UI has taken them. On the UI thread itself it completes at once. Once
        ///     the user has closed the window the frame is dropped and the task is already complete (DR-154).
        /// </summary>
        /// <param name="frame">The frame, <c>(H, W, 3)</c>; it stays the caller's, copied before this returns its task.</param>
        /// <param name="cancellationToken">Cancels the wait for the UI thread; the frame may still be shown.</param>
        /// <returns>The pending render.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="frame"/> is <see langword="null"/>.</exception>
        /// <exception cref="ArgumentException">Thrown for a frame that is not <c>(H, W, 3)</c>, closed window or not.</exception>
        /// <exception cref="OperationCanceledException">Thrown, or through the task, when <paramref name="cancellationToken"/> is cancelled first.</exception>
        public ValueTask RenderAsync(NDArray frame, CancellationToken cancellationToken = default) {
            cancellationToken.ThrowIfCancellationRequested();
            byte[] bgra = ViewerFrames.ToBgra(frame, out int width, out int height);
            if (_closed)
                return default;
            if (Dispatcher.UIThread.CheckAccess()) {
                ShowFrameUnlessClosed(bgra, width, height);
                return default;
            }

            // The shared UI thread outlives the window, so the posted frame always runs: closed by then, it is dropped there.
            Task shown = Dispatcher.UIThread.InvokeAsync(() => ShowFrameUnlessClosed(bgra, width, height), DispatcherPriority.MaxValue).GetTask();
            return new ValueTask(shown.WaitAsync(cancellationToken));
        }

        /// <summary>
        ///     Shows the frame unless the window has closed, on the UI thread: a frame posted before the user's X runs after the
        ///     window is gone, and is dropped then (DR-154).
        /// </summary>
        /// <param name="bgra">The frame as opaque BGRA rows.</param>
        /// <param name="width">The frame's width.</param>
        /// <param name="height">The frame's height.</param>
        private void ShowFrameUnlessClosed(byte[] bgra, int width, int height) {
            if (!_closed)
                ShowFrame(bgra, width, height);
        }

        /// <summary>
        ///     Shows a frame's pixels one screen pixel each (DR-99): the image control is given the frame's size in physical
        ///     pixels divided by the window's scale, in device-independent pixels, and the bitmap is stretched into exactly
        ///     that box, which at the window's scale is the bitmap's own size on screen, an identity mapping; interpolation is
        ///     off, so even a box that layout rounding moved by a fraction of a pixel blends no colour in. The frame replaces
        ///     the previous one, whose bitmap is released, and its size becomes the client size a later change of scale
        ///     refits to. UI thread only.
        /// </summary>
        /// <param name="bgra">The frame as opaque BGRA rows (<see cref="ViewerFrames.ToBgra"/>); kept, never changed.</param>
        /// <param name="width">The frame's width.</param>
        /// <param name="height">The frame's height.</param>
        /// <remarks>
        ///     Footgun, measured on Avalonia 12.1 at 150%: a bitmap's own DPI does not size the image control (it measures
        ///     the bitmap at its pixel size in device-independent pixels, so the frame showed magnified by the scale), which
        ///     is why the box is set explicitly here.
        /// </remarks>
        private void ShowFrame(byte[] bgra, int width, int height) {
            Bitmap bitmap = ToBitmap(bgra, width, height);
            if (_image == null) {
                _image = new AVImage {
                    Stretch = global::Avalonia.Media.Stretch.Fill,
                    HorizontalAlignment = global::Avalonia.Layout.HorizontalAlignment.Left,
                    VerticalAlignment = global::Avalonia.Layout.VerticalAlignment.Top,
                };
                // nearest texel: should layout ever land the bitmap a fraction of a pixel off, no colour is blended in
                global::Avalonia.Media.RenderOptions.SetBitmapInterpolationMode(_image, global::Avalonia.Media.Imaging.BitmapInterpolationMode.None);
                Content = _image;
            }

            double scaling = RenderScaling;
            _image.Width = width / scaling;
            _image.Height = height / scaling;
            // the compositor holds its own reference to a bitmap it still draws, so the replaced one can go now
            var replaced = _image.Source as Bitmap;
            _image.Source = bitmap;
            replaced?.Dispose();
            _shownBgra = bgra;
            _frameWidth = width;
            _frameHeight = height;
        }

        /// <summary>A frame's BGRA pixels as an Avalonia bitmap.</summary>
        /// <param name="bgra">The pixels, rows top first, <c>4 × width</c> bytes each; copied by the bitmap.</param>
        /// <param name="width">The width in pixels.</param>
        /// <param name="height">The height in pixels.</param>
        /// <returns>A new bitmap the window takes over.</returns>
        private static Bitmap ToBitmap(byte[] bgra, int width, int height) {
            // pinned only while Avalonia copies the pixels into its own bitmap
            System.Runtime.InteropServices.GCHandle pin = System.Runtime.InteropServices.GCHandle.Alloc(bgra, System.Runtime.InteropServices.GCHandleType.Pinned);
            try {
                return new Bitmap(global::Avalonia.Platform.PixelFormat.Bgra8888, global::Avalonia.Platform.AlphaFormat.Opaque, pin.AddrOfPinnedObject(),
                                  new PixelSize(width, height), new global::Avalonia.Vector(96, 96), width * 4);
            } finally {
                pin.Free();
            }
        }

        /// <summary>Marks the window as open, after Avalonia's own handling.</summary>
        /// <param name="e">The event's arguments, passed on.</param>
        protected override void OnOpened(EventArgs e) {
            base.OnOpened(e);
            ReadyResetEvent.Set();
        }

        /// <summary>
        ///     Hides the window (the contract's <see cref="IEnvViewer.Close"/>): the Avalonia app is shared by every viewer of
        ///     the process, so the window is not destroyed. From another thread the hide is posted to the UI thread and this
        ///     returns at once. A window the user has closed is left as it is (DR-154).
        /// </summary>
        void IEnvViewer.Close() {
            if (_closed)
                return;
            //invoke if required
            if (!Dispatcher.UIThread.CheckAccess()) {
                Dispatcher.UIThread.InvokeAsync(HideUnlessClosed, DispatcherPriority.MaxValue);
                return;
            }

            HideUnlessClosed();
        }

        /// <summary>
        ///     Hides the window without blocking (DR-85); completes once the UI thread has hidden it. A window the user has
        ///     closed gives a completed task (DR-154).
        /// </summary>
        /// <returns>The pending close.</returns>
        public ValueTask CloseAsync() {
            if (_closed)
                return default;
            if (Dispatcher.UIThread.CheckAccess()) {
                HideUnlessClosed();
                return default;
            }

            return new ValueTask(Dispatcher.UIThread.InvokeAsync(HideUnlessClosed, DispatcherPriority.MaxValue).GetTask());
        }

        /// <summary>The hide, on the UI thread, unless the user's X closed the window while it waited there (DR-154).</summary>
        private void HideUnlessClosed() {
            if (!_closed)
                Hide();
        }

        /// <summary>
        ///     Marks the window closed (DR-154): the user's X with input off, or Avalonia closing it. Later frames are dropped
        ///     and a close does nothing. With input on the user's X never gets here: <see cref="OnClosing"/> cancels it and
        ///     reports it.
        /// </summary>
        /// <param name="e">The event's arguments, passed on after the mark.</param>
        protected override void OnClosed(EventArgs e) {
            _closed = true;
            base.OnClosed(e);
        }

        /// <summary>0.2's name for closing: hides the window as <see cref="IEnvViewer.Close"/> does, kept so 0.2 code compiles until 2.0 (DR-58, DR-85).</summary>
        [Obsolete("0.2's name: close through IEnvViewer.Close() (hides the window). Removed in 2.0.")]
        public void CloseEnvironment() => ((IEnvViewer)this).Close();

        /// <summary>
        ///     Starts reporting input: keys, the close button (which from now on only reports and no longer closes), the
        ///     user's resizes and the mouse. Safe from any thread; calling it again does nothing more.
        /// </summary>
        public void BeginInput() => _inputEnabled = true;

        /// <summary>Takes the input reported since the last call, oldest first. Safe from any thread.</summary>
        /// <returns>The inputs; empty when there are none.</returns>
        public IReadOnlyList<ViewerInput> TakeInput() {
            var taken = new List<ViewerInput>();
            while (_input.TryDequeue(out ViewerInput input))
                taken.Add(input);
            return taken;
        }

        /// <summary>Reports a key press once per hold (no auto-repeat), when input is on and the key has an SDL keycode.</summary>
        /// <param name="e">The key event; marked handled when reported.</param>
        protected override void OnKeyDown(KeyEventArgs e) {
            base.OnKeyDown(e);
            if (!_inputEnabled || !SdlKeys.TryGetValue(e.Key, out int code))
                return;
            // A key already held is the system repeating it: pygame reports no repeats unless asked to.
            if (_held.Add(e.Key))
                _input.Enqueue(ViewerInput.KeyDown(code));
            e.Handled = true;
        }

        /// <summary>Reports a key release, when input is on and the key has an SDL keycode.</summary>
        /// <param name="e">The key event; marked handled when reported.</param>
        protected override void OnKeyUp(KeyEventArgs e) {
            base.OnKeyUp(e);
            if (!_inputEnabled || !SdlKeys.TryGetValue(e.Key, out int code))
                return;
            _held.Remove(e.Key);
            _input.Enqueue(ViewerInput.KeyUp(code));
            e.Handled = true;
        }

        /// <summary>
        ///     With input on, turns the user's close button into a <see cref="ViewerInputKind.Close"/> report and keeps the
        ///     window open, as a pygame window stays open until the program quits; any other close goes ahead.
        /// </summary>
        /// <param name="e">The closing event; cancelled when reported.</param>
        protected override void OnClosing(WindowClosingEventArgs e) {
            base.OnClosing(e);
            if (_inputEnabled && !e.IsProgrammatic && e.CloseReason == WindowCloseReason.WindowClosing) {
                e.Cancel = true;
                _input.Enqueue(ViewerInput.Close());
            }
        }

        /// <summary>
        ///     Reports a new client size, in physical pixels (the frame's unit, DR-99), whatever made it (a drag, maximizing,
        ///     snapping, another program), as SDL reports every size change of a pygame window; only a resize by the
        ///     window's own code (<see cref="WindowResizeReason.Application"/>, a refit to a new scale included) is not the
        ///     user's and is left out.
        /// </summary>
        /// <param name="e">The resize event.</param>
        protected override void OnResized(WindowResizedEventArgs e) {
            base.OnResized(e);
            if (!_inputEnabled || e.Reason == WindowResizeReason.Application)
                return;
            double scaling = RenderScaling;
            int width = (int)Math.Round(e.ClientSize.Width * scaling), height = (int)Math.Round(e.ClientSize.Height * scaling);
            if (width > 0 && height > 0)
                _input.Enqueue(ViewerInput.Resized(width, height));
        }

        /// <summary>
        ///     Reports a mouse button press at the pointer, in physical pixels from the client area's top-left (DR-70, DR-99:
        ///     the frame's pixels; GLFW's numbering of the buttons), when input is on; buttons beyond the three are not reported.
        /// </summary>
        /// <param name="e">The pointer event; marked handled when reported.</param>
        protected override void OnPointerPressed(PointerPressedEventArgs e) {
            base.OnPointerPressed(e);
            if (!_inputEnabled || !MouseButton(e.GetCurrentPoint(this).Properties.PointerUpdateKind, out int button))
                return;
            Point at = e.GetPosition(this) * RenderScaling;
            _input.Enqueue(ViewerInput.MouseDown(button, at.X, at.Y));
            e.Handled = true;
        }

        /// <summary>Reports a mouse button release at the pointer, in physical pixels (DR-99), when input is on.</summary>
        /// <param name="e">The pointer event; marked handled when reported.</param>
        protected override void OnPointerReleased(PointerReleasedEventArgs e) {
            base.OnPointerReleased(e);
            if (!_inputEnabled || !MouseButton(e.GetCurrentPoint(this).Properties.PointerUpdateKind, out int button))
                return;
            Point at = e.GetPosition(this) * RenderScaling;
            _input.Enqueue(ViewerInput.MouseUp(button, at.X, at.Y));
            e.Handled = true;
        }

        /// <summary>Reports the pointer's new position, in physical pixels (DR-99), when input is on (Avalonia captures it to the window while a button is held).</summary>
        /// <param name="e">The pointer event.</param>
        protected override void OnPointerMoved(PointerEventArgs e) {
            base.OnPointerMoved(e);
            if (!_inputEnabled)
                return;
            Point at = e.GetPosition(this) * RenderScaling;
            _input.Enqueue(ViewerInput.MouseMove(at.X, at.Y));
        }

        /// <summary>Reports a turn of the wheel in notches, positive away from the user, at the pointer in physical pixels (DR-99), when input is on.</summary>
        /// <param name="e">The wheel event; marked handled when reported.</param>
        protected override void OnPointerWheelChanged(PointerWheelEventArgs e) {
            base.OnPointerWheelChanged(e);
            if (!_inputEnabled)
                return;
            Point at = e.GetPosition(this) * RenderScaling;
            _input.Enqueue(ViewerInput.Scroll(e.Delta.X, e.Delta.Y, at.X, at.Y));
            e.Handled = true;
        }

        /// <summary>GLFW's number of the button an Avalonia pointer update pressed or released.</summary>
        /// <param name="kind">The update.</param>
        /// <param name="button">The button, when it is the left, right or middle one.</param>
        /// <returns>Whether the update pressed or released one of the three.</returns>
        private static bool MouseButton(PointerUpdateKind kind, out int button) {
            button = kind switch {
                PointerUpdateKind.LeftButtonPressed or PointerUpdateKind.LeftButtonReleased => ViewerInput.LeftButton,
                PointerUpdateKind.RightButtonPressed or PointerUpdateKind.RightButtonReleased => ViewerInput.RightButton,
                PointerUpdateKind.MiddleButtonPressed or PointerUpdateKind.MiddleButtonReleased => ViewerInput.MiddleButton,
                _ => -1,
            };
            return button >= 0;
        }

        /// <summary>
        ///     The SDL keycode of each of Avalonia's keys (DR-47): the character a key names for the keys that type one
        ///     (unshifted, as on a US layout for the punctuation keys), <see cref="KeyCode.ScancodeMask"/> codes for the rest.
        ///     Filled through the indexer, so Avalonia's aliases of one value (<c>Enter</c> and <c>Return</c>) cannot clash.
        /// </summary>
        private static readonly Dictionary<Key, int> SdlKeys = BuildKeyMap();

        /// <summary>Builds <see cref="SdlKeys"/>.</summary>
        /// <returns>The map.</returns>
        private static Dictionary<Key, int> BuildKeyMap() {
            var map = new Dictionary<Key, int> {
                [Key.Back] = KeyCode.Backspace, [Key.Tab] = KeyCode.Tab, [Key.Enter] = KeyCode.Return,
                [Key.Escape] = KeyCode.Escape, [Key.Space] = KeyCode.Space, [Key.OemQuotes] = KeyCode.Quote,
                [Key.OemComma] = KeyCode.Comma, [Key.OemMinus] = KeyCode.Minus, [Key.OemPeriod] = KeyCode.Period,
                [Key.OemQuestion] = KeyCode.Slash, [Key.OemSemicolon] = KeyCode.Semicolon, [Key.OemPlus] = KeyCode.EqualsSign,
                [Key.OemOpenBrackets] = KeyCode.LeftBracket, [Key.OemPipe] = KeyCode.Backslash,
                [Key.OemCloseBrackets] = KeyCode.RightBracket, [Key.OemTilde] = KeyCode.Backquote, [Key.Delete] = KeyCode.Delete,
                [Key.CapsLock] = KeyCode.CapsLock, [Key.PrintScreen] = KeyCode.PrintScreen, [Key.Scroll] = KeyCode.ScrollLock,
                [Key.Pause] = KeyCode.Pause, [Key.Insert] = KeyCode.Insert, [Key.Home] = KeyCode.Home,
                [Key.PageUp] = KeyCode.PageUp, [Key.End] = KeyCode.End, [Key.PageDown] = KeyCode.PageDown,
                [Key.Right] = KeyCode.Right, [Key.Left] = KeyCode.Left, [Key.Down] = KeyCode.Down,
                [Key.Up] = KeyCode.Up, [Key.NumLock] = KeyCode.NumLock, [Key.Divide] = KeyCode.KeypadDivide,
                [Key.Multiply] = KeyCode.KeypadMultiply, [Key.Subtract] = KeyCode.KeypadMinus,
                [Key.Add] = KeyCode.KeypadPlus, [Key.Decimal] = KeyCode.KeypadPeriod,
                [Key.Apps] = KeyCode.Menu, [Key.LeftCtrl] = KeyCode.LeftCtrl, [Key.LeftShift] = KeyCode.LeftShift,
                [Key.LeftAlt] = KeyCode.LeftAlt, [Key.LWin] = KeyCode.LeftGui, [Key.RightCtrl] = KeyCode.RightCtrl,
                [Key.RightShift] = KeyCode.RightShift, [Key.RightAlt] = KeyCode.RightAlt, [Key.RWin] = KeyCode.RightGui,
            };
            // The letters, digits, keypad digits and function keys by name, so nothing depends on the enumeration's values.
            for (int i = 0; i < 26; i++)
                map[Enum.Parse<Key>(((char)('A' + i)).ToString())] = KeyCode.A + i;
            for (int i = 0; i < 10; i++) {
                map[Enum.Parse<Key>($"D{i}")] = KeyCode.Digit0 + i;
                // SDL numbers the keypad 1 to 9, then 0.
                map[Enum.Parse<Key>($"NumPad{i}")] = i == 0 ? KeyCode.Keypad0 : KeyCode.Keypad1 + (i - 1);
            }

            // SDL's F1 to F12 run on from F1, F13 to F15 from F13.
            for (int i = 1; i <= 15; i++)
                map[Enum.Parse<Key>($"F{i}")] = i <= 12 ? KeyCode.F1 + (i - 1) : KeyCode.F13 + (i - 13);
            return map;
        }
    }
}
