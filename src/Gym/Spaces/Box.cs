#nullable enable
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using Gym.Exceptions;
using Gym.Utils;
using NumSharp;

namespace Gym.Spaces {
    /// <summary>Which side of a <see cref="Box"/> <see cref="Box.IsBounded(BoundedMannerEnum)"/> checks; Gymnasium spells it as a string.</summary>
    public enum BoundedMannerEnum {
        /// <summary>Bounded below and above (<c>"both"</c>).</summary>
        Both,

        /// <summary>Bounded below (<c>"below"</c>).</summary>
        Below,

        /// <summary>Bounded above (<c>"above"</c>).</summary>
        Above
    }

    /// <summary>
    ///     A possibly unbounded box in R^n: every element is an array of <see cref="Shape"/> and <see cref="DType"/> whose
    ///     entries lie within <see cref="Low"/> and <see cref="High"/> (each interval closed, or open to infinity). It describes
    ///     continuous observations and actions, such as CartPole's observation; an integer dtype makes it a discrete grid.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     The box owns <see cref="Low"/>, <see cref="High"/>, <see cref="BoundedBelow"/> and <see cref="BoundedAbove"/> and
    ///     releases them in <see cref="Space.Dispose()"/>. They are exposed as they are, so writing into them changes the space,
    ///     as writing into Gymnasium's <c>space.low</c> does.
    ///     </para>
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/spaces/box.py#L64">gymnasium/spaces/box.py</see>.</para>
    /// </remarks>
    public class Box : Space<NDArray>, IEquatable<Box> {
        /// <summary>The cached <c>repr</c> of <see cref="Low"/> (Gymnasium's <c>low_repr</c>), computed on first <see cref="ToString"/>.</summary>
        private string? _lowRepr;

        /// <summary>The cached <c>repr</c> of <see cref="High"/> (Gymnasium's <c>high_repr</c>).</summary>
        private string? _highRepr;

        /// <summary>A box whose every entry lies in [<paramref name="low"/>, <paramref name="high"/>] (scalar bounds).</summary>
        /// <param name="low">The lower bound of every entry; <c>double.NegativeInfinity</c> for none (a signed integer dtype stores its minimum).</param>
        /// <param name="high">The upper bound of every entry; <c>double.PositiveInfinity</c> for none.</param>
        /// <param name="shape">The shape; <see langword="null"/> is <c>(1,)</c>, as for Gymnasium's scalar bounds.</param>
        /// <param name="dtype">The dtype: integer, floating or bool; <see langword="null"/> is float32, Gymnasium's default.</param>
        /// <param name="seed">An integer seed, a generator to share, or <see langword="null"/> for a lazy entropy-seeded one.</param>
        /// <exception cref="NumSharp.ValueError">Thrown for a NaN bound, a bound outside the dtype, an infinite bound of an unsigned or bool dtype, <c>low &gt; high</c>, or a dtype that is not integer, floating or bool, with Gymnasium's messages.</exception>
        /// <exception cref="Error">Thrown when an integer <paramref name="seed"/> is negative.</exception>
        public Box(double low, double high, Shape? shape = null, DType? dtype = null, SpaceSeed? seed = null)
            : this(Bound.Of(low), Bound.Of(high), shape, dtype, seed) { }

        /// <summary>A box with per-entry bounds: the shape is the arrays' (they must agree), or <paramref name="shape"/> when given.</summary>
        /// <param name="low">The lower bounds; read, never kept (the box stores a copy in its dtype).</param>
        /// <param name="high">The upper bounds; read, never kept.</param>
        /// <param name="shape">The shape, or <see langword="null"/> to take the bounds'.</param>
        /// <param name="dtype">The dtype; <see langword="null"/> is float32.</param>
        /// <param name="seed">An integer seed, a generator to share, or <see langword="null"/>.</param>
        /// <exception cref="NumSharp.ValueError">Thrown for shapes that differ, a NaN bound, a bound outside the dtype, an infinite bound of an unsigned or bool dtype, or <c>low &gt; high</c>.</exception>
        /// <exception cref="Error">Thrown when an integer <paramref name="seed"/> is negative.</exception>
        public Box(NDArray low, NDArray high, Shape? shape = null, DType? dtype = null, SpaceSeed? seed = null)
            : this(Bound.Of(low), Bound.Of(high), shape, dtype, seed) { }

        /// <summary>
        ///     0.2's <c>new Box(low, high, np.float32)</c>, the dtype third, kept so 0.2 code compiles until 2.0 (DR-58): the same
        ///     box as <c>new Box(low, high, dtype: dtype)</c>, of shape <c>(1,)</c>, Gymnasium's for scalar bounds.
        /// </summary>
        /// <param name="low">The lower bound of every entry.</param>
        /// <param name="high">The upper bound of every entry.</param>
        /// <param name="dType">
        ///     The dtype. Named as 0.2 named it, so 1.0's <c>dtype:</c> calls never bind here: with the same name, a named
        ///     <c>dtype:</c> argument would prefer this overload (<c>DType</c> over <c>DType?</c>) or turn ambiguous.
        /// </param>
        /// <param name="seed">An integer seed, a generator to share, or <see langword="null"/>.</param>
        /// <exception cref="NumSharp.ValueError">Thrown as the shape-taking constructor throws, with Gymnasium's messages.</exception>
        /// <exception cref="Error">Thrown when an integer <paramref name="seed"/> is negative.</exception>
        /// <remarks>Footgun: next to it, <c>new Box(low, high, null)</c> is ambiguous (a <see cref="Shape"/> or a dtype); name the argument.</remarks>
        [Obsolete("0.2's argument order: write new Box(low, high, dtype: dtype); the third positional argument is the shape. Removed in 2.0 with Gym.Legacy.")]
        public Box(double low, double high, DType dType, SpaceSeed? seed = null)
            : this(low, high, null, dType, seed) { }

        /// <summary>
        ///     0.2's <c>new Box(lowArray, highArray, np.float32)</c>, the dtype third, kept so 0.2 code compiles until 2.0
        ///     (DR-58): the same box as <c>new Box(low, high, dtype: dtype)</c>, of the bounds' shape.
        /// </summary>
        /// <param name="low">The lower bounds; read, never kept.</param>
        /// <param name="high">The upper bounds; read, never kept.</param>
        /// <param name="dType">
        ///     The dtype. Named as 0.2 named it, so 1.0's <c>dtype:</c> calls never bind here: with the same name, a named
        ///     <c>dtype:</c> argument would prefer this overload (<c>DType</c> over <c>DType?</c>) or turn ambiguous.
        /// </param>
        /// <param name="seed">An integer seed, a generator to share, or <see langword="null"/>.</param>
        /// <exception cref="NumSharp.ValueError">Thrown as the shape-taking constructor throws, with Gymnasium's messages.</exception>
        /// <exception cref="Error">Thrown when an integer <paramref name="seed"/> is negative.</exception>
        /// <remarks>Footgun: next to it, <c>new Box(low, high, null)</c> is ambiguous (a <see cref="Shape"/> or a dtype); name the argument.</remarks>
        [Obsolete("0.2's argument order: write new Box(low, high, dtype: dtype); the third positional argument is the shape. Removed in 2.0 with Gym.Legacy.")]
        public Box(NDArray low, NDArray high, DType dType, SpaceSeed? seed = null)
            : this(low, high, null, dType, seed) { }

        /// <summary>A box with per-entry lower bounds and a scalar upper bound.</summary>
        /// <param name="low">The lower bounds; read, never kept.</param>
        /// <param name="high">The upper bound of every entry.</param>
        /// <param name="shape">The shape, or <see langword="null"/> to take <paramref name="low"/>'s.</param>
        /// <param name="dtype">The dtype; <see langword="null"/> is float32.</param>
        /// <param name="seed">An integer seed, a generator to share, or <see langword="null"/>.</param>
        /// <exception cref="NumSharp.ValueError">Thrown as for the other constructors.</exception>
        /// <exception cref="Error">Thrown when an integer <paramref name="seed"/> is negative.</exception>
        public Box(NDArray low, double high, Shape? shape = null, DType? dtype = null, SpaceSeed? seed = null)
            : this(Bound.Of(low), Bound.Of(high), shape, dtype, seed) { }

        /// <summary>A box with a scalar lower bound and per-entry upper bounds.</summary>
        /// <param name="low">The lower bound of every entry.</param>
        /// <param name="high">The upper bounds; read, never kept.</param>
        /// <param name="shape">The shape, or <see langword="null"/> to take <paramref name="high"/>'s.</param>
        /// <param name="dtype">The dtype; <see langword="null"/> is float32.</param>
        /// <param name="seed">An integer seed, a generator to share, or <see langword="null"/>.</param>
        /// <exception cref="NumSharp.ValueError">Thrown as for the other constructors.</exception>
        /// <exception cref="Error">Thrown when an integer <paramref name="seed"/> is negative.</exception>
        public Box(double low, NDArray high, Shape? shape = null, DType? dtype = null, SpaceSeed? seed = null)
            : this(Bound.Of(low), Bound.Of(high), shape, dtype, seed) { }

        /// <summary>The shared constructor: Gymnasium's <c>Box.__init__</c>, step by step.</summary>
        /// <param name="low">The lower bound, scalar or array.</param>
        /// <param name="high">The upper bound, scalar or array.</param>
        /// <param name="shape">The shape, or <see langword="null"/> to infer it.</param>
        /// <param name="dtype">The dtype, or <see langword="null"/> for float32.</param>
        /// <param name="seed">The seed.</param>
        /// <exception cref="NumSharp.ValueError">Thrown for every invalid argument, with Gymnasium's message.</exception>
        /// <exception cref="Error">Thrown when an integer <paramref name="seed"/> is negative.</exception>
        private Box(Bound low, Bound high, Shape? shape, DType? dtype, SpaceSeed? seed)
            : base(ResolveShape(low, high, shape), ResolveDType(dtype), null) {
            DType elementType = DType;
            Shape boxShape = Shape;
            // Disallowed before casting: out of range, NaN, and infinities an unsigned or bool dtype cannot hold.
            (double dtypeMin, double dtypeMax) = DTypeRange(elementType);
            (NDArray lowArray, NDArray boundedBelow) = CastLow(low, dtypeMin, elementType, boxShape);
            (NDArray highArray, NDArray boundedAbove) = CastHigh(high, dtypeMax, elementType, boxShape);
            Low = lowArray;
            High = highArray;
            BoundedBelow = boundedBelow;
            BoundedAbove = boundedAbove;

            // Rechecked for the case where both a shape and array bounds were given.
            if (!SameShape(Low.Shape, boxShape))
                throw new ValueError($"Box low.shape doesn't match provided shape, low.shape={ShapeRepr(Low.Shape)}, shape={ShapeRepr(boxShape)}");
            if (!SameShape(High.Shape, boxShape))
                throw new ValueError($"Box high.shape doesn't match provided shape, high.shape={ShapeRepr(High.Shape)}, shape={ShapeRepr(boxShape)}");

            using (NDArray inverted = Low > High) {
                if (np.any(inverted))
                    throw new ValueError($"Box all low values must be less than or equal to high (some values break this), low={PyBuiltins.Str(Low)}, high={PyBuiltins.Str(High)}");
            }

            // Seeded last, as Gymnasium's super().__init__ runs after validation: a rejected box draws nothing.
            if (seed is { } given) {
                if (given.Generator != null)
                    NpRandom = given.Generator;
                else
                    Seed(given.Value);
            }
        }

        /// <summary>The lower bounds, an array of <see cref="Shape"/> and <see cref="DType"/> (Gymnasium's <c>low</c>); a signed integer box stores its dtype's minimum where the bound was <c>-inf</c>.</summary>
        public NDArray Low { get; }

        /// <summary>The upper bounds (Gymnasium's <c>high</c>).</summary>
        public NDArray High { get; }

        /// <summary>Where the box is bounded below: a bool array of <see cref="Shape"/> (Gymnasium's <c>bounded_below</c>, <c>-inf &lt; low</c>).</summary>
        public NDArray BoundedBelow { get; }

        /// <summary>Where the box is bounded above (Gymnasium's <c>bounded_above</c>, <c>high &lt; inf</c>).</summary>
        public NDArray BoundedAbove { get; }

        /// <summary>The element dtype; never <see langword="null"/> for a box.</summary>
        public new DType DType => base.DType!;

        /// <summary>The shape of every element; never <see langword="null"/> for a box.</summary>
        public new Shape Shape => base.Shape!.Value;

        /// <inheritdoc />
        public override bool IsNpFlattenable => true;

        /// <summary>
        ///     Whether the box is bounded (Gymnasium's <c>is_bounded</c>): on both sides, below or above, in every entry.
        /// </summary>
        /// <param name="manner"><c>"both"</c>, <c>"below"</c> or <c>"above"</c>.</param>
        /// <returns><see langword="true"/> when bounded in that manner.</returns>
        /// <exception cref="NumSharp.ValueError">Thrown for another manner: <c>manner is not in {'below', 'above', 'both'}, actual value: …</c>.</exception>
        public bool IsBounded(string manner = "both") {
            bool below = np.all(BoundedBelow);
            bool above = np.all(BoundedAbove);
            return manner switch {
                "both" => below && above,
                "below" => below,
                "above" => above,
                _ => throw new ValueError($"manner is not in {{'below', 'above', 'both'}}, actual value: {manner}"),
            };
        }

        /// <summary>The enum spelling of <see cref="IsBounded(string)"/>, kept from Gym.NET's earlier API.</summary>
        /// <param name="manner">The side to check.</param>
        /// <returns><see langword="true"/> when bounded in that manner.</returns>
        /// <exception cref="ArgumentOutOfRangeException">Thrown for a value outside the enum.</exception>
        public bool IsBounded(BoundedMannerEnum manner) => manner switch {
            BoundedMannerEnum.Both => IsBounded("both"),
            BoundedMannerEnum.Below => IsBounded("below"),
            BoundedMannerEnum.Above => IsBounded("above"),
            _ => throw new ArgumentOutOfRangeException(nameof(manner), manner, "Unsupported BoundedMannerEnum value."),
        };

        /// <summary>
        ///     Draws one element (Gymnasium's <c>sample</c>), each entry from the distribution its interval calls for:
        ///     uniform on <c>[a, b]</c>, a shifted exponential on <c>[a, inf)</c>, a shifted negative exponential on
        ///     <c>(-inf, b]</c>, a standard normal on <c>(-inf, inf)</c>. Integer boxes floor the draw (from <c>[a, b + 1)</c>)
        ///     and clip it to the dtype.
        /// </summary>
        /// <param name="mask">Must be <see langword="null"/>: a box takes no mask.</param>
        /// <param name="probability">Must be <see langword="null"/>.</param>
        /// <returns>A new array of <see cref="Shape"/> and <see cref="DType"/>, owned by the caller.</returns>
        /// <exception cref="Error">Thrown when a mask or a probability mask is given, with Gymnasium's message.</exception>
        /// <remarks>
        ///     <para>
        ///     The generator calls are Gymnasium's, in its order and sizes (one <c>normal</c>, two <c>exponential</c> and one
        ///     <c>uniform</c> call over the entries of each category in C order), and the arithmetic is its float64 arithmetic,
        ///     so a box seeded like Gymnasium's draws the same bits. Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/spaces/box.py#L399">gymnasium/spaces/box.py</see>.
        ///     </para>
        ///     <para>
        ///     Cost: an env's action space is sampled every step, so the draw allocates little more than the array it returns
        ///     (about 0.6 KB for a float box, where building it from NumSharp temporaries cost 10.3 KB, most of Pendulum's step).
        ///     The bounds and masks are read in place, the scratch comes from the stack or a pool, a category with no entries
        ///     draws nothing (NumPy's empty draw consumes no generator state), the uniform category draws <c>next_double</c>
        ///     straight from the generator under its lock (NumPy's <c>low + (high - low) * next_double()</c>, unless a range
        ///     is one <c>uniform</c> refuses: then <c>uniform</c> itself runs and raises), and a float32 or float64 result is
        ///     written straight into the new array. Integer, bool and float16 boxes take NumSharp's cast as before.
        ///     </para>
        /// </remarks>
        public override NDArray Sample(object? mask = null, object? probability = null) {
            if (mask is not null)
                throw new Error($"Box.sample cannot be provided a mask, actual value: {PyBuiltins.Str(mask)}");
            if (probability is not null)
                throw new Error($"Box.sample cannot be provided a probability mask, actual value: {PyBuiltins.Str(probability)}");

            int size = checked((int)Shape.size);
            bool isFloat = DType.kind == 'f';

            // Three float64 rows of scratch (low, high, the sample): on the stack for an action-sized box, else rented, so
            // a step's sample allocates no arrays of its own. np.empty(self.shape) holds float64 garbage NumPy never reads,
            // and neither does this: every entry belongs to exactly one category below.
            double[]? rented = null;
            Span<double> scratch = size <= StackSampleLimit
                ? stackalloc double[3 * StackSampleLimit]
                : (rented = ArrayPool<double>.Shared.Rent(checked(3 * size)));
            try {
                Span<double> low = scratch.Slice(0, size);
                Span<double> high = scratch.Slice(size, size);
                Span<double> sample = scratch.Slice(2 * size, size);
                ReadDoubles(Low, low);
                // high = self.high if float else self.high.astype("int64") + 1, so floor() can reach high itself; int64
                // wraps at its maximum as NumPy's array addition does.
                if (isFloat) {
                    ReadDoubles(High, high);
                } else {
                    long[] highInts = ToInt64s(High);
                    for (int i = 0; i < size; i++)
                        high[i] = (double)unchecked(highInts[i] + 1);
                }

                // The masks are the box's own bool arrays, read in place (a copy only for an unusual layout).
                ReadOnlySpan<bool> below = BoolsOf(BoundedBelow), above = BoolsOf(BoundedAbove);

                // The four categories, Gymnasium's masks: unbounded, low_bounded (below only), upp_bounded (above only),
                // bounded. Their entries are visited in C order below, as sample[mask] = draws assigns them.
                int unboundedCount = 0, lowerOnlyCount = 0, upperOnlyCount = 0, boundedCount = 0;
                for (int i = 0; i < size; i++) {
                    if (!below[i] && !above[i])
                        unboundedCount++;
                    else if (!below[i] && above[i])
                        upperOnlyCount++;
                    else if (below[i] && !above[i])
                        lowerOnlyCount++;
                    else
                        boundedCount++;
                }

                // NpRandom is read once per draw, as Gymnasium's self.np_random is, even for a category that draws nothing:
                // the first read creates an unseeded space's generator, which an empty box's sample does in Gymnasium too.
                Generator random = NpRandom;
                if (unboundedCount > 0) {
                    using NDArray normal = random.normal(size: new Shape(unboundedCount));
                    ScatterDraws(sample, below, above, Category.Unbounded, normal, 1.0, default);
                }

                random = NpRandom;
                if (lowerOnlyCount > 0) {
                    using NDArray exponential = random.exponential(size: new Shape(lowerOnlyCount));
                    ScatterDraws(sample, below, above, Category.LowerOnly, exponential, 1.0, low);
                }

                random = NpRandom;
                if (upperOnlyCount > 0) {
                    using NDArray exponential = random.exponential(size: new Shape(upperOnlyCount));
                    ScatterDraws(sample, below, above, Category.UpperOnly, exponential, -1.0, high);
                }

                random = NpRandom;
                if (boundedCount > 0 && !TryDrawUniform(random, sample, low, high, below, above)) {
                    // A range uniform refuses (an infinite, NaN or negative high - low, possible only after writing into
                    // Low or High): NumSharp's uniform over the category's bounds raises exactly what it raised before.
                    double[] lowB = new double[boundedCount], highB = new double[boundedCount];
                    for (int i = 0, k = 0; i < size; i++) {
                        if (below[i] && above[i]) {
                            lowB[k] = low[i];
                            highB[k] = high[i];
                            k++;
                        }
                    }

                    using NDArray lowArray = np.array(lowB);
                    using NDArray highArray = np.array(highB);
                    using NDArray uniform = random.uniform(lowArray, highArray, new Shape(boundedCount));
                    ScatterDraws(sample, below, above, Category.Bounded, uniform, 1.0, default);
                }

                if (DType.kind is 'i' or 'u' or 'b') {
                    for (int i = 0; i < size; i++)
                        sample[i] = Math.Floor(sample[i]);
                }

                // Clip values that would overflow the integer dtype; float64 cannot represent int64's limits, so int64 keeps a
                // margin of 2 to stay inside after the cast.
                if (DType.kind is 'i' or 'u') {
                    (double dtypeMin, double dtypeMax) = DTypeRange(DType);
                    if (DType.typecode == NPTypeCode.Int64) {
                        dtypeMin = (double)(long.MinValue + 2L);
                        dtypeMax = (double)(long.MaxValue - 2L);
                    }

                    for (int i = 0; i < size; i++)
                        sample[i] = Math.Min(Math.Max(sample[i], dtypeMin), dtypeMax);
                }

                // sample.astype(self.dtype): float32 and float64 written straight into the new array (C#'s double-to-float
                // conversion rounds to nearest even, as NumPy's cast does); every other dtype through NumSharp's cast. The
                // new array takes the box's own Shape: NumSharp's shapes are immutable and share their dimensions between
                // arrays by design, and an allocation lays out a fresh C-order shape itself when given a view's.
                if (DType.isnative && DType.typecode == NPTypeCode.Single) {
                    var floats = new NDArray(DType, Shape, fillZeros: false);
                    Span<float> values = floats.Unsafe.Span<float>();
                    for (int i = 0; i < size; i++)
                        values[i] = (float)sample[i];
                    return floats;
                }

                if (DType.isnative && DType.typecode == NPTypeCode.Double) {
                    var doubles = new NDArray(DType, Shape, fillZeros: false);
                    sample.CopyTo(doubles.Unsafe.Span<double>());
                    return doubles;
                }

                NDArray result = Cast(sample.ToArray(), DType, Shape);
                if (DType.typecode == NPTypeCode.Int64) {
                    // float64 is coarser than int64 near its limits, so the cast can land just outside the bounds: clip again.
                    using (result) {
                        return np.clip(result, Low, High);
                    }
                }

                return result;
            } finally {
                if (rented is not null)
                    ArrayPool<double>.Shared.Return(rented);
            }
        }

        /// <summary>
        ///     Draws one element, typed (DR-86, DR-97): Gymnasium's box takes no mask or probability (it raises for either), so
        ///     its typed form takes nothing. A call <c>box.Sample()</c> on a <see cref="Box"/> reference binds this overload; it
        ///     draws exactly what <see cref="Sample(object, object)"/> draws without masks.
        /// </summary>
        /// <returns>A new array of <see cref="Shape"/> and <see cref="DType"/>, owned by the caller.</returns>
        public NDArray Sample() => Sample((object?)null, (object?)null);

        /// <summary>
        ///     Reseeds the space's generator (Gymnasium's <c>seed</c>), typed (DR-86): a simple space's seed is one integer, so
        ///     it comes back as a <see cref="BigInteger"/> where <see cref="Space.Seed(BigInteger?)"/> returns it boxed.
        /// </summary>
        /// <param name="seed">Any non-negative integer, or <see langword="null"/> for a fresh generator from OS entropy.</param>
        /// <returns>The seed used: <paramref name="seed"/> itself, or the 128-bit entropy of an unseeded call, which reproduces it.</returns>
        /// <exception cref="Error">Thrown when <paramref name="seed"/> is negative, with Gymnasium's message.</exception>
        /// <exception cref="InvalidCastException">Thrown by a subclass whose seeding returns something other than one integer.</exception>
        /// <remarks>Footgun: a call through a <see cref="Space"/> reference binds the untyped base method, which returns the same seed as an <see langword="object"/>.</remarks>
        public new BigInteger Seed(BigInteger? seed = null) => (BigInteger)base.Seed(seed);

        /// <summary>
        ///     Whether <paramref name="x"/> is an element (Gymnasium's <c>contains</c>): an array whose dtype casts safely to the
        ///     box's, of the box's shape, inside the bounds. Anything else is converted to an array of the box's dtype first,
        ///     with Gymnasium's warning, and is not an element when it cannot be.
        /// </summary>
        /// <param name="x">The candidate: an <see cref="NDArray"/>, a .NET array or list, or a number.</param>
        /// <returns><see langword="true"/> for an element.</returns>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/spaces/box.py#L478">gymnasium/spaces/box.py</see>.</remarks>
        public override bool Contains(object? x) {
            NDArray? owned = null;
            NDArray candidate;
            if (x is NDArray array) {
                candidate = array;
            } else {
                Logger.Warn("Casting input x to numpy array.");
                try {
                    owned = AsArray(x, DType);
                } catch (Exception e) when (e is ValueError or TypeError or OverflowError or OverflowException or ArgumentException or InvalidCastException or NotSupportedException) {
                    // np.asarray's ValueError, TypeError and OverflowError (NumSharp's since 0.81.0) make Gymnasium return
                    // False; .NET's conversion failures (a checked cast's OverflowException among them) are the same
                    // refusals.
                    return false;
                }

                candidate = owned;
            }

            try {
                if (!np.can_cast(candidate.dtype, DType) || !SameShape(candidate.Shape, Shape))
                    return false;
                using NDArray atLeastLow = candidate >= Low;
                using NDArray atMostHigh = candidate <= High;
                return np.all(atLeastLow) && np.all(atMostHigh);
            } finally {
                owned?.Dispose();
            }
        }

        /// <summary>Converts samples to nested lists (Gymnasium's <c>to_jsonable</c>, <c>sample.tolist()</c>).</summary>
        /// <param name="samples">Samples of this box.</param>
        /// <returns>One nested list per sample.</returns>
        public override object ToJsonable(IEnumerable<NDArray> samples) => samples.Select(s => PythonList(s)).ToList();

        /// <summary>Converts nested lists back to arrays of the box's dtype (Gymnasium's <c>from_jsonable</c>, <c>np.asarray(sample, dtype)</c>).</summary>
        /// <param name="jsonable">Values <see cref="ToJsonable(IEnumerable{NDArray})"/> produced, or numbers.</param>
        /// <returns>New arrays, owned by the caller.</returns>
        /// <exception cref="ArgumentException">Thrown for a value that cannot become an array.</exception>
        public override IList<NDArray> FromJsonable(object jsonable) => JsonList(jsonable).Select(v => AsArray(v, DType)).ToList();

        /// <summary>
        ///     Gymnasium's <c>repr</c>: <c>Box(low, high, shape, dtype)</c>, each bound shortened to its value when it is the
        ///     same for every entry: <c>Box(-1.0, 2.0, (3, 4), float32)</c>, <c>Box([-1. -2.], [2. 4.], (2,), float32)</c>.
        /// </summary>
        /// <returns>The text.</returns>
        public override string ToString() {
            _lowRepr ??= ArrayShortRepr(Low);
            _highRepr ??= ArrayShortRepr(High);
            return $"Box({_lowRepr}, {_highRepr}, {ShapeRepr(Shape)}, {Discrete.DTypeName(DType)})";
        }

        /// <summary>Gymnasium's <c>==</c>: the same shape and dtype, and bounds equal within <c>np.allclose</c>.</summary>
        /// <param name="other">The other box.</param>
        /// <returns><see langword="true"/> when equal.</returns>
        public bool Equals(Box? other) {
            if (other is null)
                return false;
            if (ReferenceEquals(this, other))
                return true;
            return SameShape(Shape, other.Shape) && DType == other.DType && np.allclose(Low, other.Low) && np.allclose(High, other.High);
        }

        /// <inheritdoc />
        public override bool Equals(object? obj) => obj is Box other && Equals(other);

        /// <summary>A hash over the shape and dtype, which equal boxes share (their bounds only need to be close).</summary>
        /// <returns>The hash.</returns>
        public override int GetHashCode() => HashCode.Combine(ShapeRepr(Shape), Discrete.DTypeName(DType));

        /// <summary>Value equality, as <see cref="Equals(Box)"/>.</summary>
        /// <param name="left">A box.</param>
        /// <param name="right">A box.</param>
        /// <returns><see langword="true"/> when equal.</returns>
        public static bool operator ==(Box? left, Box? right) => left is null ? right is null : left.Equals(right);

        /// <summary>Value inequality.</summary>
        /// <param name="left">A box.</param>
        /// <param name="right">A box.</param>
        /// <returns><see langword="true"/> when not equal.</returns>
        public static bool operator !=(Box? left, Box? right) => !(left == right);

        /// <inheritdoc />
        protected override void Dispose(bool disposing) {
            if (disposing) {
                Low.Dispose();
                High.Dispose();
                BoundedBelow.Dispose();
                BoundedAbove.Dispose();
            }

            base.Dispose(disposing);
        }

        /// <summary>A bound as given: a number (Gymnasium's <c>is_float_integer</c>) or an array.</summary>
        /// <param name="Scalar">The number, when <paramref name="Array"/> is <see langword="null"/>.</param>
        /// <param name="Array">The array, or <see langword="null"/> for a number.</param>
        private readonly record struct Bound(double Scalar, [property: NDBorrowed] NDArray? Array) {
            /// <summary>A scalar bound.</summary>
            /// <param name="value">The value.</param>
            /// <returns>The bound.</returns>
            public static Bound Of(double value) => new(value, null);

            /// <summary>
            ///     An array bound, or a scalar one for a 0-d integer or float array: that is a NumPy scalar (DR-08), which
            ///     Gymnasium's <c>is_float_integer</c> takes as a number, so <c>Box(np.zeros(1)[0], np.ones(1)[0])</c> has shape
            ///     <c>(1,)</c>, not <c>()</c>. Pass the shape <c>()</c> explicitly for a 0-d box.
            /// </summary>
            /// <param name="value">The array.</param>
            /// <returns>The bound.</returns>
            /// <exception cref="ArgumentNullException">Thrown for <see langword="null"/>: Gymnasium's <c>None</c> bound is no bound shape can come from.</exception>
            public static Bound Of(NDArray value) {
                if (value is null)
                    throw new ArgumentNullException(nameof(value));
                if (value.ndim == 0 && value.dtype.kind is 'i' or 'u' or 'f')
                    return new(Convert.ToDouble(value.GetAtIndex(0), CultureInfo.InvariantCulture), null);
                return new(0, value);
            }
        }

        /// <summary>Gymnasium's shape inference: the given shape, else the arrays' (which must agree), else <c>(1,)</c> for scalars.</summary>
        /// <param name="low">The lower bound.</param>
        /// <param name="high">The upper bound.</param>
        /// <param name="shape">The given shape, or <see langword="null"/>.</param>
        /// <returns>The shape.</returns>
        /// <exception cref="NumSharp.ValueError">Thrown when two array bounds have different shapes.</exception>
        private static Shape ResolveShape(Bound low, Bound high, Shape? shape) {
            if (shape is { } given)
                return given;
            if (low.Array is not null && high.Array is not null) {
                if (!SameShape(low.Array.Shape, high.Array.Shape))
                    throw new ValueError($"Box low.shape and high.shape don't match, low.shape={ShapeRepr(low.Array.Shape)}, high.shape={ShapeRepr(high.Array.Shape)}");
                return Clean(low.Array.Shape);
            }

            if (low.Array is not null)
                return Clean(low.Array.Shape);
            if (high.Array is not null)
                return Clean(high.Array.Shape);
            return new Shape(1L);
        }

        /// <summary>The dtype a constructor was given, validated: <see langword="null"/> is float32; it must be integer, floating or bool.</summary>
        /// <param name="dtype">The dtype.</param>
        /// <returns>The dtype to use.</returns>
        /// <exception cref="NumSharp.ValueError">Thrown for any other kind.</exception>
        private static DType ResolveDType(DType? dtype) {
            DType resolved = dtype ?? np.float32;
            if (resolved.kind is not ('i' or 'u' or 'f' or 'b'))
                throw new ValueError($"Invalid Box dtype ({Discrete.DTypeName(resolved)}), must be an integer, floating, or bool dtype");
            return resolved;
        }

        /// <summary>A dtype's range as Gymnasium reads it: 0..1 for bool, <c>finfo</c> for floats, <c>iinfo</c> for integers.</summary>
        /// <param name="dtype">The dtype.</param>
        /// <returns>The minimum and maximum, as doubles (exact for every dtype but the 64-bit integers' extremes).</returns>
        private static (double Min, double Max) DTypeRange(DType dtype) {
            if (dtype.kind == 'b')
                return (0, 1);
            if (dtype.kind == 'f') {
                finfo info = np.finfo(dtype);
                return ((double)info.min, (double)info.max);
            }

            iinfo ints = np.iinfo(dtype);
            return (ints.min, dtype.typecode == NPTypeCode.UInt64 ? ulong.MaxValue : ints.max);
        }

        /// <summary>Gymnasium's <c>_cast_low</c>: the lower bound in the box's dtype, and where it is finite.</summary>
        /// <param name="low">The bound as given.</param>
        /// <param name="dtypeMin">The dtype's minimum.</param>
        /// <param name="dtype">The box's dtype.</param>
        /// <param name="shape">The box's shape.</param>
        /// <returns>The cast bound and <c>bounded_below</c>, both new arrays the box owns.</returns>
        /// <exception cref="NumSharp.ValueError">Thrown for NaN, an infinity the dtype cannot hold, or a value below the dtype.</exception>
        private static (NDArray Low, NDArray BoundedBelow) CastLow(Bound low, double dtypeMin, DType dtype, Shape shape) {
            if (low.Array is null) {
                double value = low.Scalar;
                NDArray boundedBelow = np.full(shape, double.NegativeInfinity < value, np.@bool);
                if (double.IsNaN(value))
                    throw new ValueError($"No low value can be equal to `np.nan`, low={PyBuiltins.FloatRepr(value)}");
                if (double.IsNegativeInfinity(value)) {
                    if (dtype.kind == 'i')
                        value = dtypeMin;
                    else if (dtype.kind is 'u' or 'b')
                        throw new ValueError($"Box unsigned int dtype don't support `-np.inf`, low={PyBuiltins.FloatRepr(value)}");
                } else if (value < dtypeMin) {
                    throw new ValueError($"Box low is out of bounds of the dtype range, low={PyBuiltins.FloatRepr(value)}, min dtype={NumberRepr(dtypeMin, dtype)}");
                }

                return (Full(shape, value, dtype), boundedBelow);
            }

            NDArray given = low.Array;
            if (given.dtype.kind is not ('f' or 'i' or 'u' or 'b'))
                throw new ValueError($"Box low must be a floating, integer, or bool dtype, actual dtype={Discrete.DTypeName(given.dtype)}");
            using (NDArray nan = np.isnan(given)) {
                if (np.any(nan))
                    throw new ValueError($"No low value can be equal to `np.nan`, low={PyBuiltins.Str(given)}");
            }

            NDArray bounded = given > double.NegativeInfinity;
            // A copy, because Gymnasium's low[neginf] = dtype_min writes into the caller's array and Gym.NET leaves it intact.
            using NDArray working = given.copy();
            using (NDArray neginf = np.isneginf(working)) {
                if (np.any(neginf)) {
                    if (dtype.kind == 'i')
                        working[neginf] = dtypeMin;
                    else if (dtype.kind is 'u' or 'b')
                        throw new ValueError($"Box unsigned int dtype don't support `-np.inf`, low={PyBuiltins.Str(given)}");
                } else if (working.dtype != dtype) {
                    using NDArray under = working < dtypeMin;
                    if (np.any(under))
                        throw new ValueError($"Box low is out of bounds of the dtype range, low={PyBuiltins.Str(given)}, min dtype={NumberRepr(dtypeMin, dtype)}");
                }
            }

            WarnIfPrecisionLowered("low", given.dtype, dtype);
            return (working.astype(dtype), bounded);
        }

        /// <summary>Gymnasium's <c>_cast_high</c>: the upper bound in the box's dtype, and where it is finite.</summary>
        /// <param name="high">The bound as given.</param>
        /// <param name="dtypeMax">The dtype's maximum.</param>
        /// <param name="dtype">The box's dtype.</param>
        /// <param name="shape">The box's shape.</param>
        /// <returns>The cast bound and <c>bounded_above</c>, both new arrays the box owns.</returns>
        /// <exception cref="NumSharp.ValueError">Thrown for NaN, an infinity the dtype cannot hold, or a value above the dtype.</exception>
        private static (NDArray High, NDArray BoundedAbove) CastHigh(Bound high, double dtypeMax, DType dtype, Shape shape) {
            if (high.Array is null) {
                double value = high.Scalar;
                NDArray boundedAbove = np.full(shape, value < double.PositiveInfinity, np.@bool);
                if (double.IsNaN(value))
                    throw new ValueError($"No high value can be equal to `np.nan`, high={PyBuiltins.FloatRepr(value)}");
                if (double.IsPositiveInfinity(value)) {
                    if (dtype.kind == 'i')
                        value = dtypeMax;
                    else if (dtype.kind is 'u' or 'b')
                        throw new ValueError($"Box unsigned int dtype don't support `np.inf`, high={PyBuiltins.FloatRepr(value)}");
                } else if (value > dtypeMax) {
                    throw new ValueError($"Box high is out of bounds of the dtype range, high={PyBuiltins.FloatRepr(value)}, max dtype={NumberRepr(dtypeMax, dtype)}");
                }

                return (Full(shape, value, dtype), boundedAbove);
            }

            NDArray given = high.Array;
            if (given.dtype.kind is not ('f' or 'i' or 'u' or 'b'))
                throw new ValueError($"Box high must be a floating or integer dtype, actual dtype={Discrete.DTypeName(given.dtype)}");
            using (NDArray nan = np.isnan(given)) {
                if (np.any(nan))
                    throw new ValueError($"No high value can be equal to `np.nan`, high={PyBuiltins.Str(given)}");
            }

            NDArray bounded = given < double.PositiveInfinity;
            using NDArray working = given.copy();
            using (NDArray posinf = np.isposinf(working)) {
                if (np.any(posinf)) {
                    if (dtype.kind == 'i')
                        working[posinf] = dtypeMax;
                    else if (dtype.kind is 'u' or 'b')
                        throw new ValueError($"Box unsigned int dtype don't support `np.inf`, high={PyBuiltins.Str(given)}");
                } else if (working.dtype != dtype) {
                    using NDArray over = working > dtypeMax;
                    if (np.any(over))
                        throw new ValueError($"Box high is out of bounds of the dtype range, high={PyBuiltins.Str(given)}, max dtype={NumberRepr(dtypeMax, dtype)}");
                }
            }

            WarnIfPrecisionLowered("high", given.dtype, dtype);
            return (working.astype(dtype), bounded);
        }

        /// <summary>Gymnasium's warning when a float bound array is cast to a less precise float dtype.</summary>
        /// <param name="which"><c>low</c> or <c>high</c>.</param>
        /// <param name="given">The bound's dtype.</param>
        /// <param name="dtype">The box's dtype.</param>
        private static void WarnIfPrecisionLowered(string which, DType given, DType dtype) {
            if (given.kind == 'f' && dtype.kind == 'f' && np.finfo(dtype).precision < np.finfo(given).precision)
                Logger.Warn($"Box {which}'s precision lowered by casting to {Discrete.DTypeName(dtype)}, current {which}.dtype={Discrete.DTypeName(given)}");
        }

        /// <summary>An array of <paramref name="shape"/> filled with <paramref name="value"/> in <paramref name="dtype"/> (<c>np.full</c>).</summary>
        /// <param name="shape">The shape.</param>
        /// <param name="value">The value, exact in the dtype after the range checks.</param>
        /// <param name="dtype">The dtype.</param>
        /// <returns>A new array.</returns>
        private static NDArray Full(Shape shape, double value, DType dtype) {
            // Integer dtypes get the value as an integer, so int64's extremes are not rounded through a double cast.
            if (dtype.kind is 'i' && value <= long.MinValue)
                return np.full(shape, long.MinValue, dtype);
            if (dtype.kind is 'i' && value >= long.MaxValue)
                return np.full(shape, long.MaxValue, dtype);
            if (dtype.kind == 'u' && value >= ulong.MaxValue)
                return np.full(shape, ulong.MaxValue, dtype);
            return np.full(shape, value, dtype);
        }

        /// <summary>A dtype's minimum or maximum as Gymnasium's f-string prints it: an int for integer dtypes, a float otherwise.</summary>
        /// <param name="value">The value.</param>
        /// <param name="dtype">The dtype.</param>
        /// <returns>The text.</returns>
        private static string NumberRepr(double value, DType dtype) {
            if (dtype.kind is 'f')
                return PyBuiltins.FloatRepr(value);
            if (dtype.typecode == NPTypeCode.UInt64 && value >= ulong.MaxValue)
                return ulong.MaxValue.ToString(CultureInfo.InvariantCulture);
            if (dtype.typecode == NPTypeCode.Int64 && value >= long.MaxValue)
                return long.MaxValue.ToString(CultureInfo.InvariantCulture);
            if (dtype.typecode == NPTypeCode.Int64 && value <= long.MinValue)
                return long.MinValue.ToString(CultureInfo.InvariantCulture);
            return ((long)value).ToString(CultureInfo.InvariantCulture);
        }

        /// <summary>
        ///     A short text for an array (Gymnasium's <c>array_short_repr</c>), what a box's <c>repr</c> prints for each bound:
        ///     the single value when every entry is the same (<c>-1.0</c>), else the whole array (<c>[-1. -2.]</c>).
        /// </summary>
        /// <param name="array">The array; an empty one prints as <c>[]</c>.</param>
        /// <returns>The text.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="array"/> is <see langword="null"/>.</exception>
        /// <remarks>
        ///     Reads every element twice (a min and a max), so it costs two passes over a large array. Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/spaces/box.py#L40">gymnasium/spaces/box.py (array_short_repr)</see>.
        /// </remarks>
        public static string ArrayShortRepr(NDArray array) {
            if (array is null)
                throw new ArgumentNullException(nameof(array));
            if (array.size != 0) {
                using NDArray min = np.min(array);
                using NDArray max = np.max(array);
                using NDArray same = min == max;
                if (same.GetBoolean())
                    return PyBuiltins.Str(min);
            }

            return PyBuiltins.Str(array);
        }

        /// <summary>
        ///     Whether a value is a number Gymnasium takes as a scalar bound (its <c>is_float_integer</c>): a Python <c>int</c>
        ///     or <c>float</c> (any .NET integer, an enum, a <see cref="BigInteger"/>, <see langword="double"/>), a NumPy
        ///     integer or floating scalar (<see langword="float"/>, <see cref="Half"/>, a 0-d integer or float array), but never
        ///     a <see langword="bool"/>, which Python counts as an <c>int</c> and Gymnasium excludes by hand.
        /// </summary>
        /// <param name="var">The value.</param>
        /// <returns><see langword="true"/> for an integer or floating scalar that is not a boolean.</returns>
        /// <remarks>
        ///     <see langword="decimal"/> has no Python or NumPy counterpart Gymnasium accepts and is refused. Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/spaces/box.py#L57">gymnasium/spaces/box.py (is_float_integer)</see>.
        /// </remarks>
        public static bool IsFloatInteger(object? var) => var switch {
            bool => false,
            NDArray { ndim: 0 } scalar => scalar.dtype.kind is 'i' or 'u' or 'f',
            NDArray => false,
            sbyte or byte or short or ushort or int or uint or long or ulong or BigInteger or Enum => true,
            double or float or Half => true,
            _ => false,
        };

        /// <summary>
        ///     Converts a candidate or JSON value to an array of <paramref name="dtype"/>, NumPy's <c>np.asarray(x, dtype)</c>:
        ///     an array is cast, and a list (any .NET array or list, nested for more dimensions), a number or a string is read
        ///     as the Python value it stands for, each item stored by the dtype as NumPy stores it. <see cref="Graph"/> reads
        ///     JSON edge links and <see cref="SpaceUtils"/> flattens through it too.
        /// </summary>
        /// <param name="value">An array, a .NET array or list, a number, or a string.</param>
        /// <param name="dtype">The dtype.</param>
        /// <returns>A new array, owned by the caller (a copy even when <paramref name="value"/> already is an array of that dtype).</returns>
        /// <exception cref="ArgumentException">Thrown for <see langword="null"/>, ragged nesting, or a value no array can be made from.</exception>
        /// <exception cref="OverflowError">Thrown for a Python int outside an integer dtype's range, NumPy's <c>OverflowError</c> (it never wraps, unlike a cast).</exception>
        /// <exception cref="NumSharp.ValueError">Thrown for a string that is not a number, or a NaN into an integer dtype.</exception>
        /// <exception cref="NumSharp.TypeError">Thrown for an item NumPy cannot store in the dtype.</exception>
        /// <remarks>
        ///     A list is packed item by item (NumPy's <c>PyArray_Pack</c>, which NumSharp's <c>np.asanyarray</c> implements):
        ///     <c>np.asarray([300, 0], dtype=np.int8)</c> raises where a cast would wrap 300 to 44, and int64 values beyond
        ///     2^53 stay exact.
        /// </remarks>
        internal static NDArray AsArray(object? value, DType dtype) {
            switch (value) {
                case null:
                    throw new ArgumentException("None cannot become a numeric array.", nameof(value));
                case NDArray array:
                    return array.astype(dtype);
                case Array or System.Collections.IList:
                    return np.asanyarray(NestedPythonList(value), dtype);
                default:
                    return np.asanyarray(value, dtype);
            }
        }

        /// <summary>
        ///     A .NET array or list as the Python list it stands for, nested lists included: a <see cref="List{T}"/> of the items,
        ///     which NumSharp reads as Python values (a typed array would otherwise be read as an ndarray and cast).
        ///     <see cref="MultiBinary"/> and <see cref="MultiDiscrete"/> read their list candidates and JSON through it too.
        /// </summary>
        /// <param name="value">The array or list.</param>
        /// <returns>The nested lists, or the value itself when it is a leaf.</returns>
        internal static object? NestedPythonList(object? value) {
            switch (value) {
                case string or NDArray:
                    return value;
                case Array { Rank: > 1 } grid: {
                    // A rectangular .NET array (int[,]) as rows of rows, as NumPy reads nested lists.
                    var flat = new List<object?>();
                    foreach (object? item in grid)
                        flat.Add(item);
                    return Rows(flat, Enumerable.Range(0, grid.Rank).Select(grid.GetLength).ToArray(), 0, 0);
                }
                case System.Collections.IList list: {
                    // Before IList would see it, a multidimensional array is folded above: its IList view is flat.
                    var items = new List<object?>(list.Count);
                    foreach (object? item in list)
                        items.Add(NestedPythonList(item));
                    return items;
                }
                default:
                    return value;
            }
        }

        /// <summary>Folds C-ordered items into nested lists of the given lengths.</summary>
        /// <param name="flat">The items in C order.</param>
        /// <param name="lengths">The length of each axis.</param>
        /// <param name="axis">The axis this list walks.</param>
        /// <param name="start">The first item's position in <paramref name="flat"/>.</param>
        /// <returns>The nested list.</returns>
        private static List<object?> Rows(List<object?> flat, int[] lengths, int axis, int start) {
            int stride = 1;
            for (int d = axis + 1; d < lengths.Length; d++)
                stride *= lengths[d];
            var rows = new List<object?>(lengths[axis]);
            for (int i = 0; i < lengths[axis]; i++)
                rows.Add(axis == lengths.Length - 1 ? flat[start + i] : Rows(flat, lengths, axis + 1, start + i * stride));
            return rows;
        }

        /// <summary>An array's entries as doubles in C order, exact for every dtype but 64-bit integers beyond 2^53.</summary>
        /// <param name="array">The array; read, not kept.</param>
        /// <returns>The values.</returns>
        private static double[] ToDoubles(NDArray array) {
            using NDArray asFloat = array.astype(np.float64);
            return asFloat.ToArray<double>();
        }

        /// <summary>An integer array's entries as <see langword="long"/>s in C order (<c>astype("int64")</c>).</summary>
        /// <param name="array">The array; read, not kept.</param>
        /// <returns>The values.</returns>
        private static long[] ToInt64s(NDArray array) {
            using NDArray asInt = array.astype(np.int64);
            return asInt.ToArray<long>();
        }

        /// <summary>
        ///     The largest box (in entries) whose <see cref="Sample(object, object)"/> keeps its float64 scratch on the stack:
        ///     every Gymnasium action space fits (Humanoid's 17 is the largest), and three rows of it are 768 bytes.
        /// </summary>
        private const int StackSampleLimit = 32;

        /// <summary>Gymnasium's four interval categories of a box entry, as <see cref="Sample(object, object)"/> draws them.</summary>
        private enum Category {
            /// <summary><c>(-inf, inf)</c>: a standard normal draw.</summary>
            Unbounded,

            /// <summary><c>[low, inf)</c>: an exponential draw shifted by <c>low</c>.</summary>
            LowerOnly,

            /// <summary><c>(-inf, high]</c>: a negated exponential draw shifted by <c>high</c>.</summary>
            UpperOnly,

            /// <summary><c>[low, high]</c>: a uniform draw.</summary>
            Bounded,
        }

        /// <summary>Whether an entry with these two mask values belongs to <paramref name="category"/>.</summary>
        /// <param name="category">The category.</param>
        /// <param name="below">The entry's <see cref="BoundedBelow"/> value.</param>
        /// <param name="above">The entry's <see cref="BoundedAbove"/> value.</param>
        /// <returns><see langword="true"/> when the entry is in the category.</returns>
        private static bool InCategory(Category category, bool below, bool above) => category switch {
            Category.Unbounded => !below && !above,
            Category.LowerOnly => below && !above,
            Category.UpperOnly => !below && above,
            _ => below && above,
        };

        /// <summary>
        ///     Writes a category's draws into its entries in C order, NumPy's <c>sample[mask] = draws</c>:
        ///     <c>sample[i] = sign * draw + offset[i]</c> (NumPy's <c>-e + high</c> order, the negation exact).
        /// </summary>
        /// <param name="sample">The sample being built.</param>
        /// <param name="below">The box's <see cref="BoundedBelow"/> values.</param>
        /// <param name="above">The box's <see cref="BoundedAbove"/> values.</param>
        /// <param name="category">The category whose entries receive the draws.</param>
        /// <param name="draws">A float64 array of one draw per entry of the category, in C order; read, not kept.</param>
        /// <param name="sign">1, or -1 for the negative exponential.</param>
        /// <param name="offset">The per-entry shift (the bound) indexed like <paramref name="sample"/>, or empty for none (a category with entries always has a non-empty sample).</param>
        private static void ScatterDraws(Span<double> sample, ReadOnlySpan<bool> below, ReadOnlySpan<bool> above, Category category, NDArray draws,
                                         double sign, ReadOnlySpan<double> offset) {
            // The generator's fresh float64 result is contiguous and read in place; any other layout is copied out once.
            ReadOnlySpan<double> values = draws.typecode == NPTypeCode.Double && draws.Unsafe.TryGetSpan(out Span<double> direct)
                ? direct
                : draws.ToArray<double>();
            for (int i = 0, k = 0; i < sample.Length; i++) {
                if (!InCategory(category, below[i], above[i]))
                    continue;
                double value = sign < 0 ? -values[k] : values[k];
                sample[i] = offset.IsEmpty ? value : value + offset[i];
                k++;
            }
        }

        /// <summary>
        ///     The bounded category's draw without NumSharp's array machinery, when every range is one <c>uniform</c> accepts:
        ///     <c>low + (high - low) * next_double()</c> per entry in C order, under the bit generator's lock, which is how
        ///     NumPy's (and NumSharp's) <c>uniform</c> over array bounds computes each element from the same stream.
        /// </summary>
        /// <param name="random">The space's generator.</param>
        /// <param name="sample">The sample being built.</param>
        /// <param name="low">The lower bounds as float64.</param>
        /// <param name="high">The upper bounds as float64 (an integer box's plus one).</param>
        /// <param name="below">The box's <see cref="BoundedBelow"/> values.</param>
        /// <param name="above">The box's <see cref="BoundedAbove"/> values.</param>
        /// <returns>
        ///     <see langword="false"/>, having drawn nothing, when some <c>high - low</c> is infinite, NaN or carries a sign bit
        ///     (a negative range or <c>-0.0</c>): <c>uniform</c> raises for those (<c>OverflowError</c>, then <c>ValueError</c>),
        ///     so the caller runs it to raise its own error; <see langword="true"/> once every bounded entry is drawn.
        /// </returns>
        /// <remarks>
        ///     Every range is checked before the first draw, as <c>uniform</c> validates before it fills, so a refused call
        ///     leaves the stream where <c>uniform</c> leaves it. The arithmetic is the same float64 subtraction, multiplication
        ///     and addition, unfused, in the same order, and <see cref="BitGenerator.NextDouble"/> is the stream the fill draws.
        /// </remarks>
        private static bool TryDrawUniform(Generator random, Span<double> sample, ReadOnlySpan<double> low, ReadOnlySpan<double> high,
                                           ReadOnlySpan<bool> below, ReadOnlySpan<bool> above) {
            for (int i = 0; i < sample.Length; i++) {
                if (!(below[i] && above[i]))
                    continue;
                double range = high[i] - low[i];
                if (!double.IsFinite(range) || double.IsNegative(range))
                    return false;
            }

            BitGenerator bits = random.bit_generator;
            // NumSharp's Generator holds this lock around every fill; drawing under it keeps a generator shared between
            // threads from tearing its state mid-draw, as it would for uniform itself.
            lock (bits.@lock) {
                for (int i = 0; i < sample.Length; i++) {
                    if (below[i] && above[i])
                        sample[i] = low[i] + (high[i] - low[i]) * bits.NextDouble();
                }
            }

            return true;
        }

        /// <summary>
        ///     An array's entries as float64 in C order into <paramref name="destination"/>, as <c>astype(np.float64)</c> gives
        ///     them: a contiguous float32 or float64 array is read in place, any other dtype or layout through a cast copy.
        /// </summary>
        /// <param name="array">The array (the box's own bound); read, not kept.</param>
        /// <param name="destination">Exactly the array's size.</param>
        private static void ReadDoubles(NDArray array, Span<double> destination) {
            if (array.typecode == NPTypeCode.Single && array.Unsafe.TryGetSpan(out Span<float> floats)) {
                // float32 to float64 is exact, as NumPy's cast.
                for (int i = 0; i < destination.Length; i++)
                    destination[i] = floats[i];
                return;
            }

            if (array.typecode == NPTypeCode.Double && array.Unsafe.TryGetSpan(out Span<double> doubles)) {
                doubles.CopyTo(destination);
                return;
            }

            ToDoubles(array).CopyTo(destination);
        }

        /// <summary>A bool mask's values in C order: the box's own contiguous array in place, any other layout copied.</summary>
        /// <param name="mask">A bool array (<see cref="BoundedBelow"/> or <see cref="BoundedAbove"/>); read, not kept.</param>
        /// <returns>The values; a view of <paramref name="mask"/>'s memory, valid while the box is alive.</returns>
        private static ReadOnlySpan<bool> BoolsOf(NDArray mask) =>
            mask.typecode == NPTypeCode.Boolean && mask.Unsafe.TryGetSpan(out Span<bool> values) ? values : mask.ToArray<bool>();

        /// <summary>The float64 sample cast to the box's dtype (<c>sample.astype(dtype)</c>): float32 rounds to nearest, integers are already floored and clipped.</summary>
        /// <param name="sample">The values.</param>
        /// <param name="dtype">The dtype.</param>
        /// <param name="shape">The shape.</param>
        /// <returns>A new array.</returns>
        private static NDArray Cast(double[] sample, DType dtype, Shape shape) {
            using NDArray flat = np.array(sample);
            using NDArray shaped = flat.reshape(shape);
            return shaped.astype(dtype);
        }

        /// <summary>Whether two shapes have the same dimensions.</summary>
        /// <param name="left">A shape.</param>
        /// <param name="right">A shape.</param>
        /// <returns><see langword="true"/> when equal.</returns>
        private static bool SameShape(Shape left, Shape right) =>
            (left.dimensions ?? Array.Empty<long>()).SequenceEqual(right.dimensions ?? Array.Empty<long>());

        /// <summary>A shape without an array's view state (offset, strides), only its dimensions.</summary>
        /// <param name="shape">An array's shape.</param>
        /// <returns>A plain shape.</returns>
        private static Shape Clean(Shape shape) => new((long[])(shape.dimensions ?? Array.Empty<long>()).Clone());
    }
}
