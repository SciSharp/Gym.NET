using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using Gym.Rendering.SdlGfx;
using Gym.Utils;
using NumSharp;

namespace Gym.Rendering {
    /// <summary>
    ///     The <c>pygame.gfxdraw</c> primitives Gymnasium's envs draw with (pygame-ce 2.5.8), including pygame's conversion
    ///     of the Python arguments, so the same inputs give the same pixels or the same error.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     Polygon vertices are floats, as Gymnasium computes them. pygame converts each coordinate with Python's
    ///     <c>int()</c> (truncation toward zero; NaN raises <see cref="ValueError"/>, an infinity
    ///     <see cref="OverflowError"/>), then to a C <c>long</c> (32 bits on the reference platform, Windows x64; larger
    ///     values raise <c>Python int too large to convert to C long</c>) and finally truncates it to Sint16 without a check:
    ///     a vertex at x = 40000 is drawn at x = -25536.
    ///     </para>
    ///     <para>
    ///     The integer arguments of <see cref="AACircle"/>, <see cref="FilledCircle"/>, <see cref="HLine"/> and
    ///     <see cref="VLine"/> are Python <c>int</c>s parsed with the <c>h</c> format: beyond a C long they raise the same
    ///     message, and beyond Sint16 <c>signed short integer is greater than maximum</c> (or <c>less than minimum</c>). Each
    ///     argument is checked in order, so the first bad one names the error, as in Python.
    ///     </para>
    ///     <para>
    ///     Python's <c>OverflowError</c> is <see cref="OverflowError"/>, the type NumSharp throws for NumPy's; its
    ///     <c>ValueError</c> is <see cref="ValueError"/>. On Linux and macOS a C long has 64 bits, so pygame there reports the
    ///     Sint16 range message for values between 2^31 and 2^63; Gym.NET follows the reference platform everywhere.
    ///     </para>
    ///     <para>Reference: <see href="https://github.com/pygame-community/pygame-ce/blob/2.5.8/src_c/gfxdraw.c">src_c/gfxdraw.c</see> (pygame-ce 2.5.8).</para>
    /// </remarks>
    public static class GfxDraw {
        /// <summary>
        ///     <c>gfxdraw.aapolygon(surface, points, color)</c>: the anti-aliased outline of the polygon, each edge drawn
        ///     without its last pixel.
        /// </summary>
        /// <param name="surface">The surface.</param>
        /// <param name="points">The vertices, at least 3, as <c>(x, y)</c> floats.</param>
        /// <param name="color">The colour; its alpha weights the blend.</param>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="surface"/> or <paramref name="points"/> is <see langword="null"/>.</exception>
        /// <exception cref="NotSupportedException">Thrown for a surface with per-pixel alpha, which the SDL_gfx port does not model.</exception>
        /// <exception cref="ValueError">Thrown for fewer than 3 points (<c>points must contain more than 2 points</c>) or a NaN coordinate.</exception>
        /// <exception cref="OverflowError">Thrown for an infinite coordinate or one beyond a C long.</exception>
        /// <remarks>
        ///     Allocates nothing for a polygon of up to <see cref="StackPolygonLimit"/> vertices: the converted coordinates
        ///     live on the stack (pygame's wrapper frees its own copy after each call), which matters to an env drawing hundreds
        ///     of polygons a frame (CarRacing's road).
        /// </remarks>
        public static void AAPolygon(Surface surface, IReadOnlyList<(double X, double Y)> points, Color color) {
            using var coordinates = new PolygonCoordinates(surface, points, stackalloc short[2 * StackPolygonLimit]);
            Check(SdlGfxPrimitives.AapolygonColor(surface, coordinates.X, coordinates.Y, color.Packed), "aapolygon");
        }

        /// <summary><c>gfxdraw.filled_polygon(surface, points, color)</c>: the polygon's interior, scanline by scanline.</summary>
        /// <param name="surface">The surface.</param>
        /// <param name="points">The vertices, at least 3, as <c>(x, y)</c> floats.</param>
        /// <param name="color">The colour; below 255 its alpha blends each filled pixel.</param>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="surface"/> or <paramref name="points"/> is <see langword="null"/>.</exception>
        /// <exception cref="NotSupportedException">Thrown for a surface with per-pixel alpha, which the SDL_gfx port does not model.</exception>
        /// <exception cref="ValueError">Thrown for fewer than 3 points or a NaN coordinate.</exception>
        /// <exception cref="OverflowError">Thrown for an infinite coordinate or one beyond a C long.</exception>
        /// <remarks>Allocates nothing for a polygon of up to <see cref="StackPolygonLimit"/> vertices, as <see cref="AAPolygon"/>.</remarks>
        public static void FilledPolygon(Surface surface, IReadOnlyList<(double X, double Y)> points, Color color) {
            using var coordinates = new PolygonCoordinates(surface, points, stackalloc short[2 * StackPolygonLimit]);
            Check(SdlGfxPrimitives.FilledPolygonColor(surface, coordinates.X, coordinates.Y, color.Packed), "filled_polygon");
        }

        /// <summary><c>gfxdraw.aacircle(surface, x, y, r, color)</c>: the anti-aliased outline of a circle.</summary>
        /// <param name="surface">The surface.</param>
        /// <param name="x">The centre's column, a Python int.</param>
        /// <param name="y">The centre's row.</param>
        /// <param name="r">The radius.</param>
        /// <param name="color">The colour.</param>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="surface"/> is <see langword="null"/>.</exception>
        /// <exception cref="NotSupportedException">Thrown for a surface with per-pixel alpha, which the SDL_gfx port does not model.</exception>
        /// <exception cref="OverflowError">Thrown for an argument outside Sint16 (with pygame's message for it).</exception>
        /// <exception cref="SdlError">Thrown for a negative radius, which SDL_gfx rejects.</exception>
        public static void AACircle(Surface surface, long x, long y, long r, Color color) {
            if (surface is null)
                throw new ArgumentNullException(nameof(surface));
            RequireOpaque(surface);
            short cx = ShortArgument(x), cy = ShortArgument(y), radius = ShortArgument(r);
            Check(SdlGfxPrimitives.AaellipseColor(surface, cx, cy, radius, radius, color.Packed), "aacircle");
        }

        /// <summary><c>gfxdraw.filled_circle(surface, x, y, r, color)</c>: a filled circle, row by row.</summary>
        /// <param name="surface">The surface.</param>
        /// <param name="x">The centre's column, a Python int.</param>
        /// <param name="y">The centre's row.</param>
        /// <param name="r">The radius.</param>
        /// <param name="color">The colour.</param>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="surface"/> is <see langword="null"/>.</exception>
        /// <exception cref="NotSupportedException">Thrown for a surface with per-pixel alpha, which the SDL_gfx port does not model.</exception>
        /// <exception cref="OverflowError">Thrown for an argument outside Sint16.</exception>
        /// <exception cref="SdlError">Thrown for a negative radius.</exception>
        public static void FilledCircle(Surface surface, long x, long y, long r, Color color) {
            if (surface is null)
                throw new ArgumentNullException(nameof(surface));
            RequireOpaque(surface);
            short cx = ShortArgument(x), cy = ShortArgument(y), radius = ShortArgument(r);
            Check(SdlGfxPrimitives.FilledCircleColor(surface, cx, cy, radius, color.Packed), "filled_circle");
        }

        /// <summary><c>gfxdraw.hline(surface, x1, x2, y, color)</c>: a horizontal line, both ends included, clipped to the surface.</summary>
        /// <param name="surface">The surface.</param>
        /// <param name="x1">One end's column, a Python int.</param>
        /// <param name="x2">The other end's column.</param>
        /// <param name="y">The row.</param>
        /// <param name="color">The colour.</param>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="surface"/> is <see langword="null"/>.</exception>
        /// <exception cref="NotSupportedException">Thrown for a surface with per-pixel alpha, which the SDL_gfx port does not model.</exception>
        /// <exception cref="OverflowError">Thrown for an argument outside Sint16.</exception>
        public static void HLine(Surface surface, long x1, long x2, long y, Color color) {
            if (surface is null)
                throw new ArgumentNullException(nameof(surface));
            RequireOpaque(surface);
            short a = ShortArgument(x1), b = ShortArgument(x2), row = ShortArgument(y);
            Check(SdlGfxPrimitives.HlineColor(surface, a, b, row, color.Packed), "hline");
        }

        /// <summary><c>gfxdraw.vline(surface, x, y1, y2, color)</c>: a vertical line, both ends included, clipped to the surface.</summary>
        /// <param name="surface">The surface.</param>
        /// <param name="x">The column, a Python int.</param>
        /// <param name="y1">One end's row.</param>
        /// <param name="y2">The other end's row.</param>
        /// <param name="color">The colour.</param>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="surface"/> is <see langword="null"/>.</exception>
        /// <exception cref="NotSupportedException">Thrown for a surface with per-pixel alpha, which the SDL_gfx port does not model.</exception>
        /// <exception cref="OverflowError">Thrown for an argument outside Sint16.</exception>
        public static void VLine(Surface surface, long x, long y1, long y2, Color color) {
            if (surface is null)
                throw new ArgumentNullException(nameof(surface));
            RequireOpaque(surface);
            short column = ShortArgument(x), a = ShortArgument(y1), b = ShortArgument(y2);
            Check(SdlGfxPrimitives.VlineColor(surface, column, a, b, color.Packed), "vline");
        }

        /// <summary>
        ///     The <c>h</c> format of <c>PyArg_ParseTuple</c> applied to a Python int: <c>PyLong_AsLong</c> first (a C long,
        ///     32 bits on the reference platform), then the Sint16 range check.
        /// </summary>
        /// <param name="value">The Python int.</param>
        /// <returns>The Sint16.</returns>
        /// <exception cref="OverflowError">Thrown with pygame's message for a value outside the C long or the Sint16 range.</exception>
        internal static short ShortArgument(long value) {
            if (value < int.MinValue || value > int.MaxValue)
                throw new OverflowError("Python int too large to convert to C long");
            if (value > short.MaxValue)
                throw new OverflowError("signed short integer is greater than maximum");
            if (value < short.MinValue)
                throw new OverflowError("signed short integer is less than minimum");
            return (short)value;
        }

        /// <summary>
        ///     pygame's <c>Sint16FromObj</c> for a float coordinate: <c>int()</c>, then <c>PyLong_AsLong</c>, then an unchecked
        ///     truncation to Sint16 (so large coordinates wrap around).
        /// </summary>
        /// <param name="value">The coordinate.</param>
        /// <returns>The Sint16 SDL_gfx draws at.</returns>
        /// <exception cref="ValueError">Thrown for NaN.</exception>
        /// <exception cref="OverflowError">Thrown for an infinity or a value beyond a C long.</exception>
        internal static short CoordinateArgument(double value) {
            BigInteger integer = PyBuiltins.Int(value);
            if (integer < int.MinValue || integer > int.MaxValue)
                throw new OverflowError("Python int too large to convert to C long");
            return unchecked((short)(int)integer);
        }

        /// <summary>
        ///     The most vertices a polygon's converted coordinates hold on the stack (<c>2 * 64</c> shorts, 256 bytes); a larger
        ///     polygon rents them from the shared pool. Every env's polygons have far fewer (CarRacing's tiles and grass 4,
        ///     LunarLander's terrain 4, its lander 6).
        /// </summary>
        private const int StackPolygonLimit = 64;

        /// <summary>
        ///     A polygon's vertices converted as <c>_gfx_aapolygoncolor</c> and <c>_gfx_filledpolygoncolor</c> convert them
        ///     (<see cref="CoordinateArgument"/>: the count check first, then every vertex's x and y in order, so the first bad
        ///     coordinate raises), in storage the caller provides (usually its <see langword="stackalloc"/>) or, for a larger
        ///     polygon, rented from <see cref="ArrayPool{T}.Shared"/> until <see cref="Dispose"/>.
        /// </summary>
        /// <remarks>
        ///     A <see langword="ref"/> struct so its spans may point at the caller's stack; use it in a <see langword="using"/>
        ///     declaration so a rented array goes back even when a coordinate's conversion throws. The validation order is
        ///     pygame's: surface, its alpha, the points, their count, then each vertex's coordinates in order.
        /// </remarks>
        private ref struct PolygonCoordinates {
            /// <summary>The rented array behind <see cref="X"/> and <see cref="Y"/>, or <see langword="null"/> when they use the caller's storage.</summary>
            private short[]? _rented;

            /// <summary>The vertices' columns, as SDL_gfx's <c>Sint16 *vx</c>.</summary>
            public Span<short> X;

            /// <summary>The vertices' rows, as SDL_gfx's <c>Sint16 *vy</c>.</summary>
            public Span<short> Y;

            /// <summary>Checks the arguments and converts every vertex.</summary>
            /// <param name="surface">The surface the polygon is drawn on.</param>
            /// <param name="points">The vertices as <c>(x, y)</c> floats; read, not kept.</param>
            /// <param name="stack">
            ///     The caller's storage, used when it holds <c>2 * points.Count</c> shorts (the columns, then the rows); a
            ///     larger polygon rents instead.
            /// </param>
            /// <exception cref="ArgumentNullException">Thrown when <paramref name="surface"/> or <paramref name="points"/> is <see langword="null"/>.</exception>
            /// <exception cref="NotSupportedException">Thrown for a surface with per-pixel alpha.</exception>
            /// <exception cref="ValueError">Thrown for fewer than 3 points or a NaN coordinate.</exception>
            /// <exception cref="OverflowError">Thrown for an infinite coordinate or one beyond a C long.</exception>
            public PolygonCoordinates(Surface surface, IReadOnlyList<(double X, double Y)> points, Span<short> stack) {
                _rented = null;
                X = default;
                Y = default;
                if (surface is null)
                    throw new ArgumentNullException(nameof(surface));
                RequireOpaque(surface);
                if (points is null)
                    throw new ArgumentNullException(nameof(points));
                int count = points.Count;
                if (count < 3)
                    throw new ValueError("points must contain more than 2 points");

                Span<short> storage = 2 * count <= stack.Length ? stack : (_rented = ArrayPool<short>.Shared.Rent(2 * count));
                X = storage.Slice(0, count);
                Y = storage.Slice(count, count);
                try {
                    // Columns and rows vertex by vertex, x before y, so the first bad coordinate names the error as in pygame.
                    for (int i = 0; i < count; i++) {
                        (double x, double y) = points[i];
                        X[i] = CoordinateArgument(x);
                        Y[i] = CoordinateArgument(y);
                    }
                } catch {
                    // A throwing constructor leaves the caller's using variable unassigned, so the rental goes back here.
                    Dispose();
                    throw;
                }
            }

            /// <summary>Returns a rented array to the pool; nothing to do for the caller's storage.</summary>
            public void Dispose() {
                if (_rented is null)
                    return;
                ArrayPool<short>.Shared.Return(_rented);
                _rented = null;
            }
        }

        /// <summary>
        ///     Refuses a surface with per-pixel alpha: the SDL_gfx port reads and writes <c>0x00RRGGBB</c> words, and SDL_gfx's
        ///     blending on an alpha surface (it composites the alpha too) is not modelled, since no env draws on one.
        /// </summary>
        /// <param name="surface">The surface, not <see langword="null"/>.</param>
        /// <exception cref="NotSupportedException">Thrown for a surface with per-pixel alpha.</exception>
        private static void RequireOpaque(Surface surface) {
            if (surface.HasAlpha)
                throw new NotSupportedException("gfxdraw on a surface with per-pixel alpha is not modelled: no Gymnasium env draws on one.");
        }

        /// <summary>Turns SDL_gfx's -1 into pygame's <c>pygame.error</c>, as the gfxdraw wrappers do.</summary>
        /// <param name="result">The primitive's return value.</param>
        /// <param name="primitive">The gfxdraw function, for the message.</param>
        /// <exception cref="SdlError">Thrown when <paramref name="result"/> is -1.</exception>
        private static void Check(int result, string primitive) {
            if (result == -1)
                throw new SdlError($"SDL_gfx rejected the arguments of gfxdraw.{primitive}.");
        }
    }

    /// <summary>
    ///     The <c>pygame.error</c> the gfxdraw functions raise when an SDL_gfx primitive returns -1 (a negative radius).
    ///     pygame's message is <c>SDL_GetError()</c>, whatever SDL error happened to be set last, so it cannot be reproduced;
    ///     this message names the primitive instead.
    /// </summary>
    public sealed class SdlError : Exception {
        /// <summary>An SDL failure with a message.</summary>
        /// <param name="message">What failed.</param>
        public SdlError(string message) : base(message) { }
    }
}
