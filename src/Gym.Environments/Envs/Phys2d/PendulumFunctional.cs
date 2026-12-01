#nullable enable
using System;
using System.Collections.Generic;
using System.Linq;
using Gym.Environments.Envs.Tabular;
using Gym.Experimental.Functional;
using Gym.Rendering;
using Gym.Spaces;
using Gym.Utils;
using NumSharp;
using static Gym.Environments.Envs.Phys2d.XlaMath;

namespace Gym.Environments.Envs.Phys2d {
    /// <summary>
    ///     Gymnasium's <c>PendulumParams</c> (a <c>flax.struct.dataclass</c>): the jax Pendulum's speed limit, step, gravity,
    ///     mass, length, initial bounds and screen, with Gymnasium's defaults.
    /// </summary>
    /// <param name="MaxSpeed">Gymnasium's <c>max_speed</c>, the angular speed's clip, 8.0.</param>
    /// <param name="Dt">Gymnasium's <c>dt</c>, the step in seconds, 0.05.</param>
    /// <param name="G">Gymnasium's <c>g</c>, 10.0.</param>
    /// <param name="M">Gymnasium's <c>m</c>, 1.0.</param>
    /// <param name="L">Gymnasium's <c>l</c>, 1.0.</param>
    /// <param name="HighX">Gymnasium's <c>high_x</c>, the initial angle's bound, pi.</param>
    /// <param name="HighY">Gymnasium's <c>high_y</c>, the initial speed's bound, 1.0.</param>
    /// <param name="ScreenDim">Gymnasium's <c>screen_dim</c>, the drawing's side, 500.</param>
    /// <remarks>
    ///     Footgun, as in Gymnasium: the env never passes params, so its functions run with the defaults compiled in;
    ///     passing a params value runs Gymnasium's other compiled program (the params traced as inputs, so
    ///     <c>3 * g / (2 * l)</c> and <c>3 / (m * l**2)</c> are computed in float32), whose last bits can differ (DR-151).
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/pendulum.py#L30">gymnasium/envs/phys2d/pendulum.py</see>.</para>
    /// </remarks>
    public sealed record PendulumParams(
        double MaxSpeed = 8.0,
        double Dt = 0.05,
        double G = 10.0,
        double M = 1.0,
        double L = 1.0,
        double HighX = Math.PI,
        double HighY = 1.0,
        int ScreenDim = 500) {
        /// <summary>Python's <c>repr</c> of the dataclass: <c>PendulumParams(max_speed=8.0, dt=0.05, ...)</c>.</summary>
        /// <returns>The text.</returns>
        public override string ToString() =>
            $"PendulumParams(max_speed={PyBuiltins.Repr(MaxSpeed)}, dt={PyBuiltins.Repr(Dt)}, g={PyBuiltins.Repr(G)}, m={PyBuiltins.Repr(M)}, "
            + $"l={PyBuiltins.Repr(L)}, high_x={PyBuiltins.Repr(HighX)}, high_y={PyBuiltins.Repr(HighY)}, screen_dim={ScreenDim})";
    }

    /// <summary>
    ///     The render state of the jax Pendulum (Gymnasium's <c>RenderStateType</c>, <c>(Surface, Clock, float | None)</c>): the
    ///     screen, a clock nothing ticks, and the last torque, which nothing ever sets.
    /// </summary>
    /// <param name="Screen">The screen, 600x400 by default (the 500x500 drawing is blitted onto it at the origin).</param>
    /// <param name="Clock">pygame's clock, kept as Gymnasium keeps it.</param>
    /// <param name="LastU">The last torque for the arrow, always <see langword="null"/>: Gymnasium's functions never set it, so the arrow is never drawn.</param>
    /// <remarks>
    ///     A Python tuple (DR-13).
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/pendulum.py#L26">gymnasium/envs/phys2d/pendulum.py</see>.</para>
    /// </remarks>
    [GymTuple]
    [PyName("RenderStateType")]
    public partial record PendulumRenderState(Surface Screen, Clock Clock, double? LastU);

    /// <summary>
    ///     Pendulum as pure functions in JAX's float32 (Gymnasium's phys2d <c>PendulumFunctional</c>), the core of
    ///     <see cref="PendulumJaxEnv"/> and <see cref="PendulumJaxVectorEnv"/>: a pendulum swung up by a torque clipped to
    ///     [-2, 2], its speed clipped to [-8, 8], never ending. Each function computes what Gymnasium's jitted function returns,
    ///     bit for bit (DR-150, DR-151): XLA's compiled program written out with <see cref="XlaMath"/>.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     The state is a float32 <c>(2,)</c> array <c>[theta, theta_dot]</c> (or <c>(2, ...)</c>: the extra axes an action of
    ///     more dimensions leaves, as in Gymnasium). The action is an array whose first entry along its first axis is the torque
    ///     (<c>clip(action, -2, 2)[0]</c>, DR-123): a <c>(1,)</c> array, or a longer one whose rest is ignored; a 0-d or empty
    ///     action raises JAX's <c>IndexError</c>, a complex one or <c>None</c> <c>clip</c>'s <c>ValueError</c>; a float16 torque
    ///     keeps its products in float16, as JAX's weak typing does; integers and booleans are float32 after the clip.
    ///     </para>
    ///     <para>
    ///     The observation is <c>[cos(theta), sin(theta), theta_dot]</c>, the reward <c>-(angle_normalize(theta)**2 + 0.1 *
    ///     theta_dot**2 + 0.001 * torque**2)</c> of the state before the step. The functions compute Gymnasium's jitted results;
    ///     the un-jitted <c>PendulumFunctional()</c> rounds each product on its own. Spaces are per instance (DR-40).
    ///     Not thread-safe.
    ///     </para>
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/pendulum.py#L43">gymnasium/envs/phys2d/pendulum.py</see>.</para>
    /// </remarks>
    public class PendulumFunctional : FuncEnv<NDArray, NDArray, NDArray, NDArray, NDArray, PendulumRenderState?, PendulumParams>, IJaxVmappable {
        /// <summary>
        ///     Creates the functional env: <paramref name="options"/> set attributes by Python name first (Gymnasium's
        ///     <c>self.__dict__.update(options)</c>), then whatever they left unset takes the class's values (the spaces).
        /// </summary>
        /// <param name="options">Attribute values by Python name, or <see langword="null"/>.</param>
        /// <exception cref="AttributeError">Thrown for a read-only attribute.</exception>
        /// <exception cref="TypeError">Thrown when a value does not fit a declared attribute's type.</exception>
        public PendulumFunctional(IReadOnlyDictionary<string, object?>? options = null) : base(options) {
            ObservationSpace ??= new Box(double.NegativeInfinity, double.PositiveInfinity, new Shape(3), np.float32);
            ActionSpace ??= new Box(-2.0, 2.0, new Shape(1), np.float32);
        }

        /// <summary>
        ///     The batched form of one of the env's functions for <see cref="Jax.Vmap"/> (DR-134): every function row by row,
        ///     which is XLA's vmapped program for Pendulum (measured equal on JAX 0.12.1 at every batch size from 1 to 140 and 14
        ///     larger ones up to 1,025, with the compiled defaults and with per-env params of equal values). Twice vmapped,
        ///     every function but the reward stays row by row (measured over 92 shapes); the reward, which XLA's two-level
        ///     program computes otherwise at shapes <c>(4, 2)</c> to <c>(4, 8)</c>, refuses a second vmap (DR-137).
        /// </summary>
        /// <param name="function">The function in one of the env's slots.</param>
        /// <returns>The batched function, or <see langword="null"/> when <paramref name="function"/> is not the env's.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="function"/> is <see langword="null"/>.</exception>
        Delegate? IJaxVmappable.Vmap(Delegate function) =>
            JaxVmapping.Vmap(this, function, typeof(PendulumFunctional), new JaxRowFunctions<NDArray, NDArray, NDArray, NDArray, NDArray, PendulumParams>(
                InitialCore, TransitionCore, ObservationCore, RewardCore, TerminalCore, StateInfoCore, TransitionInfoCore, TransitionKernel: null,
                RefusesTwice: (kind, withParams) => kind == JaxFunction.Reward));

        /// <summary>
        ///     Gymnasium's class attribute <c>max_torque</c>, 2.0: the torque's clip in every program (a constant even when params
        ///     are passed) and the action space's bound.
        /// </summary>
        public double MaxTorque { get; set; } = 2.0;

        /// <summary><c>get_default_params(**kwargs)</c>: <see cref="PendulumParams"/> with the given fields by Python name.</summary>
        /// <param name="kwargs">Field values by Python name, or <see langword="null"/>.</param>
        /// <returns>The params.</returns>
        /// <exception cref="TypeError">Thrown for a name the dataclass lacks, with Python's text.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/pendulum.py#L235">gymnasium/envs/phys2d/pendulum.py</see>.</remarks>
        public override PendulumParams GetDefaultParams(IReadOnlyDictionary<string, object?>? kwargs = null) {
            var p = new PendulumParams();
            foreach (KeyValuePair<string, object?> kwarg in kwargs ?? new Dictionary<string, object?>()) {
                p = kwarg.Key switch {
                    "max_speed" => p with { MaxSpeed = PyBuiltins.Float(kwarg.Value) },
                    "dt" => p with { Dt = PyBuiltins.Float(kwarg.Value) },
                    "g" => p with { G = PyBuiltins.Float(kwarg.Value) },
                    "m" => p with { M = PyBuiltins.Float(kwarg.Value) },
                    "l" => p with { L = PyBuiltins.Float(kwarg.Value) },
                    "high_x" => p with { HighX = PyBuiltins.Float(kwarg.Value) },
                    "high_y" => p with { HighY = PyBuiltins.Float(kwarg.Value) },
                    "screen_dim" => p with { ScreenDim = Phys2dValues.Integer(kwarg.Value) },
                    _ => throw new TypeError($"PendulumParams.__init__() got an unexpected keyword argument '{kwarg.Key}'"),
                };
            }

            return p;
        }

        /// <summary>
        ///     The initial state (<c>initial</c>): <c>jax.random.uniform(rng, (2,), minval=-high, maxval=high)</c> with
        ///     <c>high = [high_x, high_y]</c>, its scaling fused as XLA compiles it. A new float32 <c>(2,)</c> array the caller owns.
        /// </summary>
        /// <param name="rng">JAX's legacy key, a uint32 <c>(2,)</c> array.</param>
        /// <param name="params">The params, or <see langword="null"/> for the defaults compiled in.</param>
        /// <returns>The state.</returns>
        /// <exception cref="TypeError">Thrown when <paramref name="rng"/> is not a key, with JAX's text.</exception>
        /// <exception cref="ValueError">Thrown for a batch of keys, with JAX's text.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/pendulum.py#L53">gymnasium/envs/phys2d/pendulum.py</see>.</remarks>
        protected override NDArray InitialCore(object? rng, PendulumParams? @params) => np.array(InitialState(JaxRandom.KeyData(rng, "uniform"), @params));

        /// <summary>
        ///     The next state (<c>transition</c>): the torque clipped, the speed advanced by gravity and torque and clipped to
        ///     <c>max_speed</c>, the angle advanced by the new speed; XLA's program, fused where it fuses.
        /// </summary>
        /// <param name="state">The float32 <c>(2, ...)</c> state.</param>
        /// <param name="action">The action; its first entry along the first axis is the torque.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">The params, or <see langword="null"/> for the defaults compiled in.</param>
        /// <returns>The new state, float32 <c>(2, ...)</c>, which the caller owns.</returns>
        /// <exception cref="IndexError">Thrown for a 0-d or empty action, with JAX's texts.</exception>
        /// <exception cref="ValueError">Thrown for <see langword="null"/>, a complex action, or shapes that do not broadcast, with JAX's texts.</exception>
        /// <exception cref="TypeError">Thrown for a state that is not a float <c>(2, ...)</c> array.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/pendulum.py#L62">gymnasium/envs/phys2d/pendulum.py</see>.</remarks>
        protected override NDArray TransitionCore(NDArray state, NDArray action, object? rng, PendulumParams? @params) {
            (float[] theta, float[] thetaDot, long[] stateShape) = ReadState(state);
            (float[] torque, long[] torqueShape, bool half) = ReadTorque(action);
            long[] shape = Phys2dShapes.Broadcast(stateShape, torqueShape);
            int[] fromState = Phys2dShapes.Map(stateShape, shape), fromTorque = Phys2dShapes.Map(torqueShape, shape);
            int size = Phys2dShapes.Size(shape);
            var newTheta = new float[size];
            var newThetaDot = new float[size];
            for (int i = 0; i < size; i++) {
                (newTheta[i], newThetaDot[i]) = Step(theta[fromState[i]], thetaDot[fromState[i]], torque[fromTorque[i]], half, @params, MaxTorque);
            }

            return StackRows(newTheta, newThetaDot, shape);
        }

        /// <summary>The observation (<c>observation</c>): <c>[cos(theta), sin(theta), theta_dot]</c>, a new float32 <c>(3, ...)</c> array the caller owns.</summary>
        /// <param name="state">The state.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">Ignored.</param>
        /// <returns>The observation.</returns>
        /// <exception cref="TypeError">Thrown for a state that is not a float <c>(2, ...)</c> array.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/pendulum.py#L87">gymnasium/envs/phys2d/pendulum.py</see>.</remarks>
        protected override NDArray ObservationCore(NDArray state, object? rng, PendulumParams? @params) {
            (float[] theta, float[] thetaDot, long[] shape) = ReadState(state);
            int size = theta.Length;
            var values = new float[3 * size];
            for (int i = 0; i < size; i++) {
                values[i] = Cos(theta[i]);
                values[size + i] = Sin(theta[i]);
                values[2 * size + i] = thetaDot[i];
            }

            return Phys2dShapes.ToArray(values, new[] { 3L }.Concat(shape).ToArray());
        }

        /// <summary>
        ///     The reward (<c>reward</c>): <c>-(th_normalized**2 + 0.1 * theta_dot**2 + 0.001 * torque**2)</c> of the state before
        ///     the step, the angle normalized to [-pi, pi) by JAX's floor modulo; the same program with or without params. A new
        ///     float32 array the caller owns (0-d for a <c>(2,)</c> state and a <c>(1,)</c> action).
        /// </summary>
        /// <param name="state">The state before the step.</param>
        /// <param name="action">The action, whose torque the cost charges.</param>
        /// <param name="nextState">Ignored.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">Ignored: the reward reads none.</param>
        /// <returns>The reward.</returns>
        /// <exception cref="IndexError">Thrown for a 0-d or empty action, with JAX's texts.</exception>
        /// <exception cref="ValueError">Thrown for <see langword="null"/>, a complex action, or shapes that do not broadcast.</exception>
        /// <exception cref="TypeError">Thrown for a state that is not a float <c>(2, ...)</c> array.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/pendulum.py#L97">gymnasium/envs/phys2d/pendulum.py</see>.</remarks>
        protected override NDArray RewardCore(NDArray state, NDArray action, NDArray nextState, object? rng, PendulumParams? @params) {
            (float[] theta, float[] thetaDot, long[] stateShape) = ReadState(state);
            (float[] torque, long[] torqueShape, bool half) = ReadTorque(action);
            long[] shape = Phys2dShapes.Broadcast(stateShape, torqueShape);
            int[] fromState = Phys2dShapes.Map(stateShape, shape), fromTorque = Phys2dShapes.Map(torqueShape, shape);
            var values = new float[Phys2dShapes.Size(shape)];
            for (int i = 0; i < values.Length; i++)
                values[i] = RewardOf(theta[fromState[i]], thetaDot[fromState[i]], torque[fromTorque[i]], half, MaxTorque);
            return Phys2dShapes.ToArray(values, shape);
        }

        /// <summary>Whether the state is terminal (<c>terminal</c>): never, a new 0-d bool <see langword="false"/> the caller owns.</summary>
        /// <param name="state">Ignored.</param>
        /// <param name="rng">Ignored.</param>
        /// <param name="params">Ignored.</param>
        /// <returns>The flag.</returns>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/pendulum.py#L116">gymnasium/envs/phys2d/pendulum.py</see>.</remarks>
        protected override NDArray TerminalCore(NDArray state, object? rng, PendulumParams? @params) => NDArray.Scalar(false);

        /// <summary>The render state (<c>render_init</c>): a new screen (600x400 unless the keywords say otherwise), a clock and no torque.</summary>
        /// <param name="params">Ignored, as in Gymnasium.</param>
        /// <param name="kwargs"><c>screen_width</c> and <c>screen_height</c>, by Python name; <see langword="null"/> for none.</param>
        /// <returns>The render state.</returns>
        /// <exception cref="TypeError">Thrown for another keyword, with Python's text.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/pendulum.py#L200">gymnasium/envs/phys2d/pendulum.py</see>.</remarks>
        public override PendulumRenderState? RenderInit(PendulumParams? @params = default, IReadOnlyDictionary<string, object?>? kwargs = null) {
            (int width, int height) = CartPoleFunctional.ScreenSize(kwargs, "PendulumFunctional");
            return new PendulumRenderState(new Surface(width, height), new Clock(), null);
        }

        /// <summary>
        ///     The frame (<c>render_image</c>, which Gymnasium does not jit): the rod and its pivots drawn on a
        ///     <c>screen_dim</c>-square surface, flipped and blitted at the origin of the screen, which is 600x400 by default, so
        ///     its right 100 columns stay black and the drawing's top 100 rows are cut; the torque's arrow is never drawn, as
        ///     <c>last_u</c> is never set. The rod's angle is a float32 sum for a float32 state and a float64 one for a float64
        ///     state (a NumPy array assigned to the state), as Python computes it.
        /// </summary>
        /// <param name="state">The state.</param>
        /// <param name="renderState">The render state.</param>
        /// <param name="params">The params whose screen size is drawn, or <see langword="null"/> for the defaults.</param>
        /// <returns>The render state and the screen's <c>(height, width, 3)</c> uint8 frame, a new array the caller owns.</returns>
        /// <exception cref="TypeError">
        ///     Thrown for a <see langword="null"/> render state (<c>cannot unpack non-iterable NoneType object</c>), a state that
        ///     is not a float <c>(2,)</c> array (a state with extra axes cannot be drawn:
        ///     <c>Only scalar arrays can be converted to Python scalars</c>).
        /// </exception>
        /// <exception cref="ValueError">Thrown for a NaN angle, with Python's text.</exception>
        /// <exception cref="OverflowError">Thrown for an infinite angle.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/pendulum.py#L125">gymnasium/envs/phys2d/pendulum.py</see>.</remarks>
        public override (PendulumRenderState? RenderState, NDArray Frame) RenderImage(NDArray state, PendulumRenderState? renderState, PendulumParams? @params = default) {
            if (renderState is null)
                throw new TypeError("cannot unpack non-iterable NoneType object");
            (float[] theta, _, long[] shape) = ReadState(state);
            if (shape.Length != 0)
                throw new TypeError($"Only scalar arrays can be converted to Python scalars; got arr.ndim={shape.Length}");
            // Unlike the jitted functions, render_image computes on the state as given: a float64 state stays float64.
            bool single = state.typecode == NPTypeCode.Single;
            DrawFrame(renderState.Screen, single ? theta[0] : state.GetDouble(0), single, @params ?? new PendulumParams());
            return (renderState, SurfArray.ToRgbArray(renderState.Screen));
        }

        /// <summary>Closes the render state (<c>render_close</c>: pygame's <c>display.quit()</c> and <c>quit()</c>); nothing to release here.</summary>
        /// <param name="renderState">The render state; ignored.</param>
        /// <param name="params">Ignored.</param>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/phys2d/pendulum.py#L220">gymnasium/envs/phys2d/pendulum.py</see>.</remarks>
        public override void RenderClose(PendulumRenderState? renderState, PendulumParams? @params = default) { }

        /// <summary>
        ///     The initial state for a key: two unit floats from <c>jax.random.uniform</c>, scaled as XLA's program does,
        ///     <c>max(-high, fma(u, 2 * high, -high))</c>.
        /// </summary>
        /// <param name="key">The key.</param>
        /// <param name="params">The params, or <see langword="null"/> for the defaults compiled in.</param>
        /// <returns>The two floats.</returns>
        internal static float[] InitialState((uint K1, uint K2) key, PendulumParams? @params) {
            float[] unit = JaxRandom.UniformUnit(key, 2);
            float[] high = @params is null ? new[] { 3.14159274f, 1f } : new[] { F((float)@params.HighX), F((float)@params.HighY) };
            var state = new float[2];
            for (int i = 0; i < 2; i++) {
                float minval = -high[i];
                // The defaults fold maxval - minval into 6.28318548 and 2; traced params compute the same difference.
                float span = Sub(high[i], minval);
                state[i] = Max(minval, Fma(unit[i], span, minval));
            }

            return state;
        }

        /// <summary>
        ///     One element of the transition, as XLA compiled it: the default program (<c>fma(sin, 15, u * 3)</c>) or the
        ///     traced-params one (<c>fma(3g/2l, sin, 3/(m l^2) * u)</c>), then the speed and angle updates fused.
        /// </summary>
        /// <param name="theta">The angle, flushed.</param>
        /// <param name="thetaDot">The angular speed, flushed.</param>
        /// <param name="u">The torque before the clip, flushed.</param>
        /// <param name="half">Whether the torque is float16, so the default program's <c>3.0 * u</c> stays in float16.</param>
        /// <param name="params">The params, or <see langword="null"/> for the defaults compiled in.</param>
        /// <param name="maxTorque">The functional env's <c>max_torque</c>, the clip's bound (a weak constant: float16 for a float16 torque).</param>
        /// <returns>The new angle and speed.</returns>
        internal static (float Theta, float ThetaDot) Step(float theta, float thetaDot, float u, bool half, PendulumParams? @params, double maxTorque) {
            float clipped = Clip(u, half, maxTorque);
            float sin = Sin(theta);
            float speed;
            float dt, maxSpeed;
            if (@params is null) {
                // 3.0 * u: a weak constant, so a float16 torque keeps the product in float16.
                float torqueTerm = half ? HalfMul(3f, clipped) : Mul(clipped, 3f);
                speed = Fma(Fma(sin, 15f, torqueTerm), 0.05f, thetaDot);
                dt = 0.05f;
                maxSpeed = 8f;
            } else {
                float g = F((float)@params.G), m = F((float)@params.M), l = F((float)@params.L);
                dt = F((float)@params.Dt);
                maxSpeed = F((float)@params.MaxSpeed);
                float gravityTerm = Div(Mul(g, 3f), Mul(l, 2f));
                float torqueFactor = Div(3f, Mul(m, Mul(l, l)));
                speed = Fma(Fma(gravityTerm, sin, Mul(torqueFactor, clipped)), dt, thetaDot);
            }

            float newThetaDot = Min(maxSpeed, Max(-maxSpeed, speed));
            return (Fma(newThetaDot, dt, theta), newThetaDot);
        }

        /// <summary>One element of the reward, as XLA compiled it (the same program with or without params).</summary>
        /// <param name="theta">The angle, flushed.</param>
        /// <param name="thetaDot">The angular speed, flushed.</param>
        /// <param name="u">The torque before the clip, flushed.</param>
        /// <param name="half">Whether the torque is float16, so <c>0.001 * u**2</c> stays in float16 and is added unfused.</param>
        /// <param name="maxTorque">The functional env's <c>max_torque</c>, the clip's bound.</param>
        /// <returns>The float32 reward.</returns>
        internal static float RewardOf(float theta, float thetaDot, float u, bool half, double maxTorque) {
            float clipped = Clip(u, half, maxTorque);
            // ((th + pi) % (2 * pi)) - pi: XLA's remainder, then JAX's floor-modulo fix-up for a negative remainder.
            float remainder = Rem(Add(theta, 3.14159274f), 6.28318548f);
            float normalized = Add(remainder < 0f && remainder != 0f ? Add(remainder, 6.28318548f) : remainder, -3.14159274f);
            float costs = Fma(Mul(thetaDot, thetaDot), 0.1f, Mul(normalized, normalized));
            costs = half ? Add(costs, HalfMul(0.001f, HalfMul(clipped, clipped))) : Fma(Mul(clipped, clipped), 0.001f, costs);
            return -costs;
        }

        /// <summary>
        ///     <c>jnp.clip(u, -max_torque, max_torque)</c> of one element: <c>max</c> then <c>min</c>, the bounds weak constants in the
        ///     torque's type (float16 for a float16 torque, float32 otherwise), a NaN passing through.
        /// </summary>
        /// <param name="u">The torque, flushed.</param>
        /// <param name="half">Whether the torque is float16.</param>
        /// <param name="maxTorque">The bound.</param>
        /// <returns>The clipped torque.</returns>
        private static float Clip(float u, bool half, double maxTorque) {
            float bound = half ? (float)(Half)maxTorque : F((float)maxTorque);
            return Min(bound, Max(-bound, u));
        }

        /// <summary>A float16 product as XLA computes one: both operands as float16, the exact product rounded once to float16.</summary>
        /// <param name="a">An operand (a weak constant becomes float16 first).</param>
        /// <param name="b">An operand, a float16 value.</param>
        /// <returns>The float16 product, widened back to float.</returns>
        private static float HalfMul(float a, float b) => (float)(Half)((float)(Half)a * (float)(Half)b);

        /// <summary>
        ///     Reads a state as jit sees it: a float32 <c>(2, ...)</c> array as it is, a float64 one rounded (jit's x32
        ///     conversion), every value flushed; the angle and speed rows and their shape.
        /// </summary>
        /// <param name="state">The state.</param>
        /// <returns>The angles, the speeds and their shape (empty for a <c>(2,)</c> state).</returns>
        /// <exception cref="TypeError">Thrown for <see langword="null"/> or a state that is not a float <c>(2, ...)</c> array.</exception>
        internal static (float[] Theta, float[] ThetaDot, long[] Shape) ReadState(NDArray? state) {
            if (state is null || state.ndim == 0 || state.shape[0] != 2 || (state.typecode != NPTypeCode.Single && state.typecode != NPTypeCode.Double))
                throw new TypeError($"PendulumFunctional's state is a float32 (2, ...) array, as its functions make it, not {(state is null ? "None" : PyBuiltins.Repr(state))}.");
            using NDArray copy = state.astype(np.float32);
            float[] flat = copy.ToArray<float>();
            int half = flat.Length / 2;
            return (flat.Take(half).Select(F).ToArray(), flat.Skip(half).Select(F).ToArray(), state.shape.Skip(1).ToArray());
        }

        /// <summary>
        ///     Reads the torque <c>clip(action, -2, 2)[0]</c> takes: the action's first entry along its first axis (a slice of the
        ///     action's other axes), as float32 (a float16 action marked, as its products stay float16).
        /// </summary>
        /// <param name="action">The action.</param>
        /// <returns>The torques (before the clip, which is elementwise), their shape, and whether they are float16.</returns>
        /// <exception cref="ValueError">Thrown for <see langword="null"/> or a complex action, with <c>clip</c>'s texts.</exception>
        /// <exception cref="IndexError">Thrown for a 0-d or empty action, with JAX's texts.</exception>
        internal static (float[] Torque, long[] Shape, bool Half) ReadTorque(NDArray? action) {
            if (action is null)
                throw new ValueError("No input was provided to the clip function.");
            JaxArray a = JaxArray.FromNDArray(action, "action");
            if (a.DType == JaxDType.Complex64)
                throw new ValueError("Clip received a complex value either through the input or the min/max keywords. Complex values have no ordering and cannot be clipped. Please convert to a real value or array by taking the real or imaginary components via jax.numpy.real/imag respectively.");
            if (a.NDim == 0)
                throw new IndexError("Too many indices: array is 0-dimensional, but 1 were indexed");
            if (a.Shape[0] == 0)
                throw new IndexError("index is out of bounds for axis 0 with size 0");
            long[] rest = a.Shape.Skip(1).ToArray();
            int count = Phys2dShapes.Size(rest);
            var torque = new float[count];
            for (int i = 0; i < count; i++)
                torque[i] = F((float)a.Real[i]);
            return (torque, rest, a.DType == JaxDType.Float16);
        }

        /// <summary>The state <c>jnp.array([theta, theta_dot])</c>: a new float32 <c>(2, ...)</c> array of the two rows.</summary>
        /// <param name="theta">The angles.</param>
        /// <param name="thetaDot">The speeds.</param>
        /// <param name="shape">Their shape.</param>
        /// <returns>The state, which the caller owns.</returns>
        internal static NDArray StackRows(float[] theta, float[] thetaDot, long[] shape) =>
            Phys2dShapes.ToArray(theta.Concat(thetaDot).ToArray(), new[] { 2L }.Concat(shape).ToArray());

        /// <summary>
        ///     Draws one frame onto <paramref name="screen"/> as Gymnasium's <c>render_image</c> does: the rod rotated by
        ///     <c>theta + pi / 2</c> (a float32 JAX sum for a float32 state, NumPy's float64 sum for a float64 one, as a double),
        ///     its pivots, the center, flipped and blitted at the origin.
        /// </summary>
        /// <param name="screen">The screen.</param>
        /// <param name="theta">The angle (a float32 value, flushed, when <paramref name="single"/>).</param>
        /// <param name="single">Whether the state is float32, so the sum is a float32 operation.</param>
        /// <param name="params">The params whose <c>screen_dim</c> is drawn.</param>
        /// <exception cref="ValueError">Thrown for a NaN angle, with Python's text.</exception>
        /// <exception cref="OverflowError">Thrown for an infinite angle.</exception>
        internal static void DrawFrame(Surface screen, double theta, bool single, PendulumParams @params) {
            int dim = @params.ScreenDim;
            var surf = new Surface(dim, dim);
            surf.Fill(new Color(255, 255, 255));

            const double bound = 2.2;
            double scale = dim / (bound * 2);
            int offset = dim / 2;
            double rodLength = 1 * scale;
            double rodWidth = 0.2 * scale;
            double l = 0, r = rodLength, t = rodWidth / 2, b = -rodWidth / 2;
            // state[0] + np.pi / 2: a float32 JAX sum (the Python float taking the array's type) or NumPy's float64 one, handed
            // to rotate_rad as a double; computed for each use, as Python does, with the same result each time.
            double angle = single ? Add((float)theta, (float)(Math.PI / 2)) : theta + Math.PI / 2;
            var transformed = new List<(double X, double Y)>(4);
            foreach ((double X, double Y) c in new[] { (l, b), (l, t), (r, t), (r, b) }) {
                Vector2 rotated = new Vector2(c.X, c.Y).RotateRad(angle);
                transformed.Add((rotated.X + offset, rotated.Y + offset));
            }

            var rodColor = new Color(204, 77, 77);
            GfxDraw.AAPolygon(surf, transformed, rodColor);
            GfxDraw.FilledPolygon(surf, transformed, rodColor);
            long pivotRadius = RenderMath.Int(rodWidth / 2);
            GfxDraw.AACircle(surf, offset, offset, pivotRadius, rodColor);
            GfxDraw.FilledCircle(surf, offset, offset, pivotRadius, rodColor);

            Vector2 rodEnd = new Vector2(rodLength, 0).RotateRad(angle);
            long endX = RenderMath.Int(rodEnd.X + offset), endY = RenderMath.Int(rodEnd.Y + offset);
            GfxDraw.AACircle(surf, endX, endY, pivotRadius, rodColor);
            GfxDraw.FilledCircle(surf, endX, endY, pivotRadius, rodColor);

            // The arrow image is loaded and drawn only when last_u is set, which never happens.
            long centerRadius = RenderMath.Int(0.05 * scale);
            GfxDraw.AACircle(surf, offset, offset, centerRadius, new Color(0, 0, 0));
            GfxDraw.FilledCircle(surf, offset, offset, centerRadius, new Color(0, 0, 0));

            surf = Gym.Rendering.Transform.Flip(surf, false, true);
            screen.Blit(surf, 0, 0);
        }
    }
}
