#nullable enable
using System;
using System.Collections.Generic;
using System.Linq;
using Gym.Envs;
using Gym.Exceptions;
using Gym.Experimental.Functional;
using Gym.Rendering;
using Gym.Spaces;
using Gym.Utils;
using Gym.Vector;
using NumSharp;

namespace Gym.Environments.Envs.Tabular {
    /// <summary>
    ///     The state of the functional CliffWalking (Gymnasium's <c>EnvState</c> of <c>tabular/cliffwalking.py</c>): the
    ///     player's <c>[row, column]</c>, the last action and whether the last move fell off the cliff, as the jitted functions
    ///     return them.
    /// </summary>
    /// <param name="PlayerPosition">The int32 <c>(2,)</c> position <c>[row, column]</c>.</param>
    /// <param name="LastAction">
    ///     The action's first entry in the action's dtype as jit converts it (int64 actions arrive as int32): a 0-d array
    ///     for a <c>(1,)</c> action; after a reset the int32 <c>-1</c>.
    /// </param>
    /// <param name="Fallen">Whether the move fell, a bool array of the action's shape (a 0-d <c>False</c> after a reset).</param>
    /// <remarks>
    ///     A Python tuple (DR-13): it converts to and from <see langword="object"/>?[], compares and prints as Python's tuple
    ///     does. The env keeps the arrays and replaces the whole state on every step; assigning a state injects it.
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/cliffwalking.py#L49">gymnasium/envs/tabular/cliffwalking.py</see>.</para>
    /// </remarks>
    [GymTuple]
    [PyName("EnvState")]
    public partial record CliffWalkingState(NDArray PlayerPosition, NDArray LastAction, NDArray Fallen) : IDisposable {
        /// <summary>
        ///     Disposes the three arrays. Footgun: the env's current state is the env's (its own dispose releases it), and a
        ///     state the env replaced is left to the finalizer, since a caller may still read it; dispose only a state no one
        ///     else holds, once.
        /// </summary>
        public void Dispose() {
            PlayerPosition?.Dispose();
            LastAction?.Dispose();
            Fallen?.Dispose();
        }
    }

    /// <summary>
    ///     The render state of the functional CliffWalking (Gymnasium's <c>RenderStateType</c>): the frame's surface, the grid's
    ///     shape and cell count, the cells' size, the cliff's cells, and the sprites, loaded once by <c>render_init</c>.
    /// </summary>
    /// <param name="Screen">The 768x256 surface every frame is drawn on.</param>
    /// <param name="Shape">The grid, <c>(4, 12)</c>.</param>
    /// <param name="NS">The number of cells, 48 (<c>nS</c>).</param>
    /// <param name="CellSize">A cell's size in pixels, <c>(64, 64)</c>.</param>
    /// <param name="Cliff">The cliff's cells, a bool <c>(4, 12)</c> array (row 3, columns 1 to 10).</param>
    /// <param name="AgentImg">The agent's sprite.</param>
    /// <param name="StartImg">The letter S.</param>
    /// <param name="GoalImg">The letter G.</param>
    /// <param name="GoalFlagImg">The goal's flag.</param>
    /// <param name="GroundImg">The ground tile.</param>
    /// <param name="CliffImgs">The cliff tiles: left, mid_a, mid_b, right.</param>
    /// <remarks>
    ///     The surface is drawn over in place by every render, as Gymnasium's is; a frame is returned as a new array.
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/cliffwalking.py#L30">gymnasium/envs/tabular/cliffwalking.py</see>.</para>
    /// </remarks>
    [GymTuple]
    [PyName("RenderStateType")]
    public partial record CliffWalkingRenderState(Surface Screen, (int Rows, int Columns) Shape, [property: PyName("nS")] int NS, (int Width, int Height) CellSize, NDArray Cliff,
        Surface AgentImg, Surface StartImg, Surface GoalImg, Surface GoalFlagImg, Surface GroundImg, IReadOnlyList<Surface> CliffImgs) : IDisposable {
        /// <summary>Disposes the cliff's array, the one native buffer (the surfaces are managed); the env disposes its render state when it is disposed.</summary>
        public void Dispose() => Cliff?.Dispose();
    }

    /// <summary>
    ///     CliffWalking as pure functions (Gymnasium's <c>CliffWalkingFunctional</c>), the core of
    ///     <see cref="CliffWalkingJaxEnv"/>: a 4x12 grid walked from <c>(3, 0)</c> to the goal <c>(3, 11)</c> along a cliff;
    ///     a step costs -1, a step onto the cliff -100 and a return to the start. Each function computes what Gymnasium's
    ///     jitted function returns, bit for bit, JAX's semantics written out (DR-121, DR-123).
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     The action is a <c>(1,)</c> array (the action space is <c>Box(0, 3, (1,), int32)</c>): 0 up, 1 right, 2 down, 3 left.
    ///     Nothing checks it, as nothing does in Gymnasium: jit converts it (int64 to int32 wrapping, float64 to float32), each
    ///     direction compares it with <c>==</c>, so a float equal to a direction moves and <c>1.5</c> does not; a 0-d action
    ///     raises JAX's <c>IndexError</c> at <c>action[0]</c>, an action of more than one element <c>TypeError</c> from the
    ///     position's reshape, and an action of one element and more axes moves and leaves a reward of that many axes less one,
    ///     which the env's <c>float(reward)</c> refuses.
    ///     </para>
    ///     <para>
    ///     Observations are int32 <c>(1,)</c> arrays <c>row * 12 + column</c>, rewards float32 arrays (0-d for a <c>(1,)</c>
    ///     action), terminal flags 0-d bool arrays: Gymnasium's jitted outputs, all new arrays the caller owns. The keys are
    ///     never read (the walk is deterministic), so any value passes as <c>rng</c>.
    ///     </para>
    ///     <para>
    ///     Footgun: Gymnasium's spaces and metadata are class attributes, one object shared by every instance; here each
    ///     instance has its own (an env owns its spaces, DR-40). <c>options</c> set attributes by Python name as Gymnasium's
    ///     <c>self.__dict__.update(options)</c> does, the spaces included.
    ///     </para>
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/cliffwalking.py#L69">gymnasium/envs/tabular/cliffwalking.py</see>.</para>
    /// </remarks>
    public class CliffWalkingFunctional : FuncEnv<CliffWalkingState, NDArray, NDArray, NDArray, NDArray, CliffWalkingRenderState?, object?>, IJaxVmappable {
        /// <summary>Gymnasium's toy-text <c>ART_CELL_SIZE</c>: the sprites are drawn for 64-pixel cells.</summary>
        private const int ArtCellSize = 64;

        /// <summary>
        ///     The batched form of one of the env's functions for <see cref="Jax.Vmap"/> (DR-134): every function row by row, the
        ///     state's three arrays each mapped over the leading axes, which is XLA's vmapped program for CliffWalking (its integer
        ///     moves and comparisons do not change under vmap; measured equal on JAX 0.12.1, 300 rows over 30 steps).
        /// </summary>
        /// <param name="function">The function in one of the env's slots.</param>
        /// <returns>The batched function, or <see langword="null"/> when <paramref name="function"/> is not the env's.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="function"/> is <see langword="null"/>.</exception>
        Delegate? IJaxVmappable.Vmap(Delegate function) =>
            JaxVmapping.Vmap(this, function, typeof(CliffWalkingFunctional), new JaxRowFunctions<CliffWalkingState, NDArray, NDArray, NDArray, NDArray, object?>(
                InitialCore, TransitionCore, ObservationCore, RewardCore, TerminalCore, StateInfoCore, TransitionInfoCore, TransitionKernel: null));

        /// <summary>The grid's rows.</summary>
        private const int Rows = 4;

        /// <summary>The grid's columns.</summary>
        private const int Columns = 12;

        /// <summary>The start cell's index, <c>3 * 12 + 0</c>.</summary>
        private const int StartIndex = 36;

        /// <summary>Gymnasium's toy-text <c>LETTER_OFFSET</c>, <c>FLAG_OFFSET</c> and <c>AGENT_OFFSET</c>: the sprites' places in a cell.</summary>
        private static readonly (int X, int Y) LetterOffset = (8, 8), FlagOffset = (28, 16), AgentOffset = (20, 20);

        /// <summary>
        ///     Initializes the environment constants: <paramref name="options"/> set attributes by Python name first (Gymnasium's
        ///     <c>self.__dict__.update(options)</c>), then whatever they left unset takes the class's values (the spaces, the
        ///     metadata).
        /// </summary>
        /// <param name="options">Attribute values by Python name, or <see langword="null"/>.</param>
        /// <exception cref="AttributeError">Thrown for a read-only attribute.</exception>
        /// <exception cref="TypeError">Thrown when a value does not fit a declared attribute's type.</exception>
        public CliffWalkingFunctional(IReadOnlyDictionary<string, object?>? options = null) : base(options) {
            // Python's class attributes stand behind the instance's: only what the options did not set takes the class's value.
            ActionSpace ??= new Box(0, 3, dtype: np.int32);
            ObservationSpace ??= new Box(0, (12 * 4) - 1, new Shape(1), np.int32);
        }

        /// <summary>
        ///     Gymnasium's class attribute <c>metadata</c> of the functional env: <c>{"render_modes": ["rgb_array"],
        ///     "render_fps": 4, "autoreset_mode": AutoresetMode.NEXT_STEP}</c>. Not the env's (<see cref="CliffWalkingJaxEnv"/>
        ///     has its own, at 50 frames a second).
        /// </summary>
        /// <remarks>A new dict on every read.</remarks>
        public static Metadata ClassMetadata => new() {
            [Metadata.RenderModesKey] = new List<string> { "rgb_array" },
            [Metadata.RenderFpsKey] = 4L,
            ["autoreset_mode"] = AutoresetMode.NextStep,
        };

        /// <summary>The functional env's <c>metadata</c>, a copy of <see cref="ClassMetadata"/> unless an option set it.</summary>
        public Metadata Metadata { get; set; } = ClassMetadata;

        /// <summary>
        ///     Gymnasium's module function <c>fell_off(player_position)</c>: whether a position is on the cliff, row 3 and a column
        ///     from 1 to 10, element by element over a stacked <c>(2, ...)</c> position (<c>(pos[0] == 3) * (pos[1] &gt;= 1) *
        ///     (pos[1] &lt;= 10)</c>).
        /// </summary>
        /// <param name="playerPosition">The position: rows first, then columns, along the first axis.</param>
        /// <returns>A new bool array of the position's trailing shape (0-d for a <c>(2,)</c> position).</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="playerPosition"/> is <see langword="null"/>.</exception>
        /// <exception cref="IndexError">Thrown for a 0-d position, or one whose first axis has fewer than two entries, with JAX's texts.</exception>
        /// <exception cref="TypeError">Thrown for a complex position, which has no order, or a dtype JAX lacks.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/cliffwalking.py#L60">gymnasium/envs/tabular/cliffwalking.py</see>.</remarks>
        public static NDArray FellOff(NDArray playerPosition) {
            if (playerPosition is null)
                throw new ArgumentNullException(nameof(playerPosition));
            JaxArray position = JaxArray.FromNDArray(playerPosition, "player_position");
            if (position.NDim == 0)
                throw new IndexError("Too many indices: array is 0-dimensional, but 1 were indexed");
            if (position.Shape[0] < 2)
                throw new IndexError($"index 1 is out of bounds for axis 0 with size {position.Shape[0]}");
            if (position.DType == JaxDType.Complex64)
                throw new TypeError("ordering comparison not supported for complex");
            long[] rest = position.Shape.Skip(1).ToArray();
            int count = position.Size / (int)position.Shape[0];
            var fallen = new double[count];
            for (int i = 0; i < count; i++) {
                double row = position.Real[i], column = position.Real[count + i];
                fallen[i] = row == 3 && column >= 1 && column <= 10 ? 1 : 0;
            }

            return new JaxArray(JaxDType.Bool, rest, fallen).ToNDArray();
        }

        /// <summary>
        ///     The initial state (<c>initial</c>): the player at <c>[3, 0]</c>, last action <c>-1</c>, not fallen; the key is not
        ///     used. New arrays the caller owns.
        /// </summary>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">Ignored (the env has none).</param>
        /// <returns>The state, as the jitted function returns it (int32 position, int32 <c>-1</c>, bool <c>False</c>).</returns>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/cliffwalking.py#L190">gymnasium/envs/tabular/cliffwalking.py</see>.</remarks>
        protected override CliffWalkingState InitialCore(object? rng, object? @params) =>
            new(np.array(new[] { 3, 0 }), NDArray.Scalar(-1), NDArray.Scalar(false));

        /// <summary>
        ///     The next state (<c>transition</c>): the move each direction's <c>==</c> selects, clamped to the grid, then back to
        ///     <c>[3, 0]</c> after a fall. The action is converted as jit converts it and never checked (DR-123).
        /// </summary>
        /// <param name="state">The state moved from.</param>
        /// <param name="action">The action, a <c>(1,)</c> array holding 0 (up), 1 (right), 2 (down) or 3 (left); <see langword="null"/> is Python's <c>None</c>.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">Ignored.</param>
        /// <returns>The new state: new arrays the caller owns.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="state"/> is <see langword="null"/>.</exception>
        /// <exception cref="TypeError">
        ///     Thrown for an action of more than one element or none (<c>cannot reshape array of shape (2, 2) (size 4) into shape
        ///     (2,) (size 2)</c>), for <see langword="null"/> (<c>'NoneType' object is not subscriptable</c>), and for a dtype JAX
        ///     lacks.
        /// </exception>
        /// <exception cref="IndexError">Thrown for a 0-d action, at <c>action[0]</c> (<c>Too many indices: array is 0-dimensional, but 1 were indexed</c>).</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/cliffwalking.py#L148">gymnasium/envs/tabular/cliffwalking.py</see>.</remarks>
        protected override CliffWalkingState TransitionCore(CliffWalkingState state, NDArray action, object? rng, object? @params) {
            if (state is null)
                throw new ArgumentNullException(nameof(state));
            (int row, int column) = Position(state);
            if (action is null) {
                // None == 2 is Python's False, so the position stands until last_action=action[0] subscripts None.
                throw new TypeError("'NoneType' object is not subscriptable");
            }

            JaxArray a = JaxArray.FromNDArray(action, "action");
            // Each element of the action moves its own copy of the position; the stacked (2, *shape) position must then
            // reshape to (2,), which only a one-element action allows.
            var rows = new int[a.Size];
            var columns = new int[a.Size];
            var fallen = new double[a.Size];
            for (int i = 0; i < a.Size; i++) {
                int down = a.ElementEquals(i, 2) ? 1 : 0, up = a.ElementEquals(i, 0) ? 1 : 0;
                int right = a.ElementEquals(i, 1) ? 1 : 0, left = a.ElementEquals(i, 3) ? 1 : 0;
                // where is the agent trying to go? (int32 arithmetic, wrapping as XLA's does)
                int r = unchecked(row + down - up), c = unchecked(column + right - left);
                // prevent out of bounds
                r = Math.Max(Math.Min(r, 3), 0);
                c = Math.Max(Math.Min(c, 11), 0);
                // if we fell off, we have to start over from scratch from (3,0)
                bool fell = r == 3 && c >= 1 && c <= 10;
                fallen[i] = fell ? 1 : 0;
                rows[i] = fell ? 3 : r;
                columns[i] = fell ? 0 : c;
            }

            if (a.Size != 1) {
                long[] stacked = new long[] { 2 }.Concat(a.Shape).ToArray();
                throw new TypeError($"cannot reshape array of shape {JaxArray.PyShape(stacked)} (size {2L * a.Size}) into shape (2,) (size 2)");
            }

            // last_action=action[0]: after the reshape, so a 0-d action fails here.
            JaxArray lastAction = a.First();
            return new CliffWalkingState(np.array(new[] { rows[0], columns[0] }), lastAction.ToNDArray(), new JaxArray(JaxDType.Bool, (long[])a.Shape.Clone(), fallen).ToNDArray());
        }

        /// <summary>The observation (<c>observation</c>): <c>row * 12 + column</c> as a new int32 <c>(1,)</c> array.</summary>
        /// <param name="state">The state.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">Ignored.</param>
        /// <returns>The observation, which the caller owns.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="state"/> is <see langword="null"/>.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/cliffwalking.py#L197">gymnasium/envs/tabular/cliffwalking.py</see>.</remarks>
        protected override NDArray ObservationCore(CliffWalkingState state, object? rng, object? @params) {
            if (state is null)
                throw new ArgumentNullException(nameof(state));
            (int row, int column) = Position(state);
            return np.array(new[] { unchecked(row * 12 + column) });
        }

        /// <summary>Whether the state is the goal (<c>terminal</c>): <c>array_equal(player_position, [3, 11])</c>, a new 0-d bool array.</summary>
        /// <param name="state">The state.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">Ignored.</param>
        /// <returns>The flag, which the caller owns.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="state"/> is <see langword="null"/>.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/cliffwalking.py#L203">gymnasium/envs/tabular/cliffwalking.py</see>.</remarks>
        protected override NDArray TerminalCore(CliffWalkingState state, object? rng, object? @params) {
            if (state is null)
                throw new ArgumentNullException(nameof(state));
            JaxArray position = JaxArray.FromNDArray(state.PlayerPosition, "player_position");
            // array_equal: the same shape, then every element.
            bool goal = position.NDim == 1 && position.Shape[0] == 2 && position.ElementEquals(0, 3) && position.ElementEquals(1, 11);
            return NDArray.Scalar(goal);
        }

        /// <summary>
        ///     The reward (<c>reward</c>): <c>-1 + (-99 * next_state.fallen[0])</c> as float32, -1.0 or -100.0; only the next
        ///     state is read.
        /// </summary>
        /// <param name="state">The state before; ignored.</param>
        /// <param name="action">The action; ignored.</param>
        /// <param name="nextState">The state after.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">Ignored.</param>
        /// <returns>A new float32 array of <c>fallen</c>'s shape less its first axis (0-d after a <c>(1,)</c> action), which the caller owns.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="nextState"/> is <see langword="null"/>.</exception>
        /// <exception cref="IndexError">Thrown for a 0-d <c>fallen</c> (a state straight from <c>initial</c>), JAX's text.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/cliffwalking.py#L207">gymnasium/envs/tabular/cliffwalking.py</see>.</remarks>
        protected override NDArray RewardCore(CliffWalkingState state, NDArray action, CliffWalkingState nextState, object? rng, object? @params) {
            if (nextState is null)
                throw new ArgumentNullException(nameof(nextState));
            JaxArray fallen = JaxArray.FromNDArray(nextState.Fallen, "fallen").First();
            // -1 + (-99 * fallen[0]) in fallen's dtype (int32 for the bool the transition stores, the weak ints adopting it),
            // then convert_element_type to float32; a complex fallen converts by its real part.
            double[] rewards = fallen.Real.Select(f => fallen.IsFloat || fallen.DType == JaxDType.Complex64
                    ? JaxArray.RoundFloat(JaxDType.Float32, -1f + -99f * (float)f)
                    : (double)(float)JaxArray.Wrap(fallen.DType == JaxDType.Bool ? JaxDType.Int32 : fallen.DType, -1 + -99 * (long)f))
                .ToArray();
            return new JaxArray(JaxDType.Float32, fallen.Shape, rewards).ToNDArray();
        }

        /// <summary>
        ///     The render state (<c>render_init</c>): a 768x256 surface, the grid, the cliff and the sprites at 64-pixel cells
        ///     (the art's own scale, so the images keep their sizes). Gymnasium also starts pygame's display here, which a
        ///     surface does not need.
        /// </summary>
        /// <param name="params">Ignored.</param>
        /// <param name="kwargs">Gymnasium's <c>screen_width</c> and <c>screen_height</c>, accepted and ignored as Gymnasium ignores them; <see langword="null"/> for none.</param>
        /// <returns>The render state, which the caller owns (its arrays detached from any NumSharp scope).</returns>
        /// <exception cref="TypeError">Thrown for another keyword, with Python's text.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/cliffwalking.py#L222">gymnasium/envs/tabular/cliffwalking.py</see>.</remarks>
        public override CliffWalkingRenderState? RenderInit(object? @params = default, IReadOnlyDictionary<string, object?>? kwargs = null) {
            foreach (string key in kwargs?.Keys ?? Enumerable.Empty<string>()) {
                if (key is not ("screen_width" or "screen_height"))
                    throw new TypeError($"CliffWalkingFunctional.render_init() got an unexpected keyword argument '{key}'");
            }

            (int Width, int Height) cellSize = (64, 64);
            // window_size = (4 * cell, 12 * cell); the surface is (window_size[1], window_size[0]): 768 wide, 256 high.
            var screen = new Surface(Columns * cellSize.Height, Rows * cellSize.Width);
            // Cliff Location
            var cliffCells = new bool[Rows * Columns];
            for (int column = 1; column < Columns - 1; column++)
                cliffCells[3 * Columns + column] = true;
            NDArray cliff;
            using (NDArray flat = np.array(cliffCells)) {
                // The reshape views flat's buffer, released here: the render state keeps a copy of its own.
                using NDArray view = flat.reshape(new Shape(Rows, Columns));
                cliff = view.copy();
            }

            // Kept by the render state past the caller's NumSharp scope (DR-96).
            NDScope.Detach(cliff);

            double scale = (double)cellSize.Width / ArtCellSize;
            return new CliffWalkingRenderState(screen, (Rows, Columns), Rows * Columns, cellSize, cliff,
                Load("agent.png", scale), Load("letter_s.png", scale), Load("letter_g.png", scale), Load("goal_flag.png", scale), Load("tile_ground.png", scale),
                new[] { Load("tile_cliff_left.png", scale), Load("tile_cliff_mid_a.png", scale), Load("tile_cliff_mid_b.png", scale), Load("tile_cliff_right.png", scale) });
        }

        /// <summary>
        ///     The frame (<c>render_image</c>): ground everywhere, the cliff's tiles, S and G with the flag, and the agent at the
        ///     state's cell, drawn over the render state's surface; the same pixels as CliffWalking-v1's frame of that cell.
        /// </summary>
        /// <param name="state">The state drawn.</param>
        /// <param name="renderState">The render state, returned as it is.</param>
        /// <param name="params">Ignored.</param>
        /// <returns>The render state and the <c>(256, 768, 3)</c> uint8 frame, a new array the caller owns.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="state"/> is <see langword="null"/>.</exception>
        /// <exception cref="TypeError">Thrown when <paramref name="renderState"/> is <see langword="null"/> (Python's <c>cannot unpack non-iterable NoneType object</c>), as after the env's close.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/cliffwalking.py#L274">gymnasium/envs/tabular/cliffwalking.py</see>.</remarks>
        public override (CliffWalkingRenderState? RenderState, NDArray Frame) RenderImage(CliffWalkingState state, CliffWalkingRenderState? renderState, object? @params = default) {
            if (renderState is null)
                throw new TypeError("cannot unpack non-iterable NoneType object");
            if (state is null)
                throw new ArgumentNullException(nameof(state));
            double scale = (double)renderState.CellSize.Width / ArtCellSize;
            IReadOnlyList<Surface> cliffImgs = renderState.CliffImgs;
            // np.flatnonzero(cliff.any(axis=0)): the cliff's first and last columns.
            bool[] cliff = renderState.Cliff.ToArray<bool>();
            int columns = renderState.Shape.Columns;
            int[] cliffColumns = Enumerable.Range(0, columns).Where(c => Enumerable.Range(0, renderState.Shape.Rows).Any(r => cliff[r * columns + c])).ToArray();
            (int letterDx, int letterDy) = (Rounded(LetterOffset.X * scale), Rounded(LetterOffset.Y * scale));
            (int flagDx, int flagDy) = (Rounded(FlagOffset.X * scale), Rounded(FlagOffset.Y * scale));
            (int agentDx, int agentDy) = (Rounded(AgentOffset.X * scale), Rounded(AgentOffset.Y * scale));
            (int row, int column) = Position(state);
            long agentCell = (long)row * 12 + column;

            Surface surface = renderState.Screen;
            for (int s = 0; s < renderState.NS; s++) {
                (int r, int c) = (s / columns, s % columns);
                (int posX, int posY) = (c * renderState.CellSize.Width, r * renderState.CellSize.Height);
                surface.Blit(renderState.GroundImg, posX, posY);

                if (cliff[r * columns + c]) {
                    Surface tile = c == cliffColumns[0] ? cliffImgs[0]
                        : c == cliffColumns[^1] ? cliffImgs[3]
                        : c % 2 == 0 ? cliffImgs[1] : cliffImgs[2];
                    surface.Blit(tile, posX, posY);
                }

                (int letterX, int letterY) = (posX + letterDx, posY + letterDy);
                if (s == StartIndex)
                    surface.Blit(renderState.StartImg, letterX, letterY);
                if (s == renderState.NS - 1) {
                    surface.Blit(renderState.GoalImg, letterX, letterY);
                    surface.Blit(renderState.GoalFlagImg, posX + flagDx, posY + flagDy);
                }

                if (s == agentCell)
                    surface.Blit(renderState.AgentImg, posX + agentDx, posY + agentDy);
            }

            return (renderState, SurfArray.ToRgbArray(surface));
        }

        /// <summary>Closes the render state (<c>render_close</c>): Gymnasium quits pygame's display here; a surface holds nothing to release.</summary>
        /// <param name="renderState">The render state; ignored.</param>
        /// <param name="params">Ignored.</param>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/cliffwalking.py#L331">gymnasium/envs/tabular/cliffwalking.py</see>.</remarks>
        public override void RenderClose(CliffWalkingRenderState? renderState, object? @params = default) { }

        /// <summary>The state's <c>[row, column]</c>, read as int32 (a position of another dtype is converted as jit converts it).</summary>
        /// <param name="state">The state.</param>
        /// <returns>The row and the column.</returns>
        /// <exception cref="IndexError">Thrown for a position of fewer than two entries, JAX's text.</exception>
        /// <exception cref="TypeError">Thrown for a position of a dtype JAX lacks.</exception>
        private static (int Row, int Column) Position(CliffWalkingState state) {
            JaxArray position = JaxArray.FromNDArray(state.PlayerPosition, "player_position");
            if (position.Size < 2)
                throw new IndexError($"index 1 is out of bounds for axis 0 with size {position.Size}");
            return ((int)position.Real[0], (int)position.Real[1]);
        }

        /// <summary>Gymnasium's <c>load</c>: a cliff_walking sprite scaled by the art scale, each side rounded as Python rounds.</summary>
        /// <param name="name">The image's file name.</param>
        /// <param name="scale">The cell size over the art's 64 pixels.</param>
        /// <returns>A new surface.</returns>
        private static Surface Load(string name, double scale) {
            Surface img = EnvAssets.Load("toy_text/cliff_walking/" + name);
            // Qualified: inside a FuncEnv the simple name Transform is the inherited transform method.
            return Gym.Rendering.Transform.Scale(img, Rounded(img.Width * scale), Rounded(img.Height * scale));
        }

        /// <summary>Python's <c>round(x)</c> (half to even) as an int.</summary>
        /// <param name="x">The value.</param>
        /// <returns>The rounded value.</returns>
        private static int Rounded(double x) => (int)PyMath.Round(x);
    }
}
