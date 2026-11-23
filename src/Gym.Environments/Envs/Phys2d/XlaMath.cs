#nullable enable
using System;

namespace Gym.Environments.Envs.Phys2d {
    /// <summary>
    ///     XLA's float32 arithmetic as JAX 0.12.1 runs jitted code on x86-64 (DR-126): every operation flushes subnormals to
    ///     zero (flush-to-zero on results, denormals-are-zero on inputs), multiply-adds that XLA's compiled program fuses are
    ///     one rounding (<see cref="Fma"/>), and <c>sin</c>/<c>cos</c> are XLA's own float32 functions, not the C runtime's.
    ///     The phys2d envs write each compiled program out with these, operation by operation, so their numbers are
    ///     Gymnasium's bit for bit.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     Which multiply-adds fuse is a property of one compiled program, not of this class: the env code reads it from XLA's
    ///     optimized program for each function and calls <see cref="Fma"/> exactly there and plain <see cref="Mul"/> and
    ///     <see cref="Add"/> elsewhere. Every member takes values that are already flushed (every result here is; pass an
    ///     outside value through <see cref="F"/> first, as XLA's denormals-are-zero mode reads it).
    ///     </para>
    ///     <para>
    ///     Footgun: Gymnasium's own numbers depend on the CPU XLA compiles for. On x86-64 without FMA, XLA rounds every
    ///     product of a multiply-add separately, so its results differ from these; these are the same on every machine
    ///     (<see cref="MathF.FusedMultiplyAdd"/> rounds once with or without the instruction).
    ///     </para>
    ///     <para>
    ///     Third-party notice: <see cref="Sin"/> and <see cref="Cos"/> are a C# translation of <c>SinCosF32</c>,
    ///     <c>PayneHanekLaneF64</c> and <c>ApplyQuadrant</c> from XLA (© The OpenXLA Authors, Apache License 2.0, at the commit
    ///     <c>97b8433b3ed82b78b742f751d2c7f510e5d78d25</c> that jaxlib 0.12.1 builds); see THIRD-PARTY-NOTICES.md. Reference:
    ///     <see href="https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/codegen/intrinsic/cpp/custom_cpp_intrinsics.cc">xla/codegen/intrinsic/cpp/custom_cpp_intrinsics.cc</see>,
    ///     <see href="https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/codegen/intrinsic/cpp/vector_ops.h">xla/codegen/intrinsic/cpp/vector_ops.h</see>.
    ///     </para>
    /// </remarks>
    internal static class XlaMath {
        /// <summary>2/pi rounded to double (<c>kTwoOverPi</c>).</summary>
        private static readonly double TwoOverPi = BitConverter.UInt64BitsToDouble(0x3FE45F306DC9C883UL);

        /// <summary>1.5 * 2^52 (<c>kMagic</c>): added to a non-negative double, it rounds to an integer and leaves it in the low mantissa bits.</summary>
        private static readonly double Magic = BitConverter.UInt64BitsToDouble(0x4338000000000000UL);

        /// <summary>pi/2 rounded to 53 bits (<c>kPiOver2Hi</c>), Payne-Hanek's product.</summary>
        private static readonly double PiOver2Hi = BitConverter.UInt64BitsToDouble(0x3FF921FB54442D18UL);

        /// <summary>The next 53 bits of pi/2 (<c>kPiOver2Mid</c>).</summary>
        private static readonly double PiOver2Mid = BitConverter.UInt64BitsToDouble(0x3C91A62633145C07UL);

        /// <summary>pi/2's first 25 bits (<c>kF32PiOver2A</c>), the reduction for |x| from 2^12 to 2^28.</summary>
        private static readonly double F32PiOver2A = BitConverter.UInt64BitsToDouble(0x3FF921FB50000000UL);

        /// <summary>pi/2's next 24 bits (<c>kF32PiOver2B</c>).</summary>
        private static readonly double F32PiOver2B = BitConverter.UInt64BitsToDouble(0x3E5110B460000000UL);

        /// <summary>pi/2 rounded to 41 bits (<c>kF32SmallPiOver2A</c>), the reduction below 2^12.</summary>
        private static readonly double F32SmallPiOver2A = BitConverter.UInt64BitsToDouble(0x3FF921FB54443000UL);

        /// <summary>The rest of pi/2 after <see cref="F32SmallPiOver2A"/> (<c>kF32SmallPiOver2B</c>).</summary>
        private static readonly double F32SmallPiOver2B = BitConverter.UInt64BitsToDouble(0xBD473DCB3B399D74UL);

        /// <summary>Below this |x| the two-part reduction is exact enough (<c>kF32SmallThreshold</c>, 2^12).</summary>
        private const double F32SmallThreshold = 4096.0;

        /// <summary>From this |x| on, Payne-Hanek's table reduction (<c>kF32FastThreshold</c>, 2^28).</summary>
        private const double F32FastThreshold = 268435456.0;

        /// <summary>The minimax fit of <c>(sin(r) - r) / r^3</c> in <c>r^2</c> on [-pi/4, pi/4], highest degree first (<c>EvalF32SinPoly</c>).</summary>
        private static readonly double[] SinPoly = {
            BitConverter.UInt64BitsToDouble(0xBE5A961A17EDC631UL), BitConverter.UInt64BitsToDouble(0x3EC71D76D1676743UL),
            BitConverter.UInt64BitsToDouble(0xBF2A019F93968C5BUL), BitConverter.UInt64BitsToDouble(0x3F81111110C87334UL),
            BitConverter.UInt64BitsToDouble(0xBFC5555555552239UL),
        };

        /// <summary>The minimax fit of <c>(cos(r) - 1) / r^2</c> in <c>r^2</c> on [-pi/4, pi/4], highest degree first (<c>EvalF32CosPoly</c>).</summary>
        private static readonly double[] CosPoly = {
            BitConverter.UInt64BitsToDouble(0xBE923C97E6419BD1UL), BitConverter.UInt64BitsToDouble(0x3EFA00EB9AF46668UL),
            BitConverter.UInt64BitsToDouble(0xBF56C16B348BC373UL), BitConverter.UInt64BitsToDouble(0x3FA55555545C514EUL),
            BitConverter.UInt64BitsToDouble(0xBFDFFFFFFFFE98AFUL),
        };

        /// <summary>21 words of 2/pi: word 0 its integer part, words 1 to 20 its bits after the binary point (<c>kTwoOverPiTable</c>).</summary>
        private static readonly ulong[] TwoOverPiTable = {
            0x0000000000000000UL, 0xa2f9836e4e441529UL, 0xfc2757d1f534ddc0UL,
            0xdb6295993c439041UL, 0xfe5163abdebbc561UL, 0xb7246e3a424dd2e0UL,
            0x06492eea09d1921cUL, 0xfe1deb1cb129a73eUL, 0xe88235f52ebb4484UL,
            0xe99c7026b45f7e41UL, 0x3991d639835339f4UL, 0x9c845f8bbdf9283bUL,
            0x1ff897ffde05980fUL, 0xef2f118b5a0a6d1fUL, 0x6d367ecf27cb09b7UL,
            0x4f463f669e5fea2dUL, 0x7527bac7ebe5f17bUL, 0x3d0739f78a5292eaUL,
            0x6bfb5fb11f8d5d08UL, 0x56033046fc7b6babUL, 0xf0cfbc209af4361dUL,
        };

        /// <summary>
        ///     Flushes a subnormal float to a zero of its sign, as XLA's flush-to-zero mode does with every result and its
        ///     denormals-are-zero mode with every input; any other value comes back unchanged.
        /// </summary>
        /// <param name="value">The value.</param>
        /// <returns><paramref name="value"/>, or a signed zero for a subnormal.</returns>
        internal static float F(float value) {
            uint bits = BitConverter.SingleToUInt32Bits(value);
            // A zero exponent field with a non-zero fraction is a subnormal: keep only the sign.
            return (bits & 0x7F800000u) == 0 ? BitConverter.UInt32BitsToSingle(bits & 0x80000000u) : value;
        }

        /// <summary>XLA's float32 <c>add</c>: rounded once, then flushed.</summary>
        /// <param name="a">A flushed value.</param>
        /// <param name="b">A flushed value.</param>
        /// <returns>The sum.</returns>
        internal static float Add(float a, float b) => F(a + b);

        /// <summary>XLA's float32 <c>subtract</c>.</summary>
        /// <param name="a">A flushed value.</param>
        /// <param name="b">A flushed value.</param>
        /// <returns>The difference.</returns>
        internal static float Sub(float a, float b) => F(a - b);

        /// <summary>XLA's float32 <c>multiply</c>, not fused with anything.</summary>
        /// <param name="a">A flushed value.</param>
        /// <param name="b">A flushed value.</param>
        /// <returns>The product.</returns>
        internal static float Mul(float a, float b) => F(a * b);

        /// <summary>XLA's float32 <c>divide</c> (a true division: XLA folds only divisions by constants into products, which callers write as <see cref="Mul"/>).</summary>
        /// <param name="a">A flushed value.</param>
        /// <param name="b">A flushed value.</param>
        /// <returns>The quotient.</returns>
        internal static float Div(float a, float b) => F(a / b);

        /// <summary>
        ///     A multiply-add XLA's compiled program fuses: <c>a * b + c</c> rounded once (LLVM's <c>fmuladd</c>, an FMA on the
        ///     reference CPU). A fused subtraction is <c>Fma(-a, b, c)</c> or <c>Fma(a, b, -c)</c>, as LLVM negates the operand.
        /// </summary>
        /// <param name="a">A flushed factor.</param>
        /// <param name="b">A flushed factor.</param>
        /// <param name="c">A flushed addend.</param>
        /// <returns>The fused result.</returns>
        internal static float Fma(float a, float b, float c) => F(MathF.FusedMultiplyAdd(a, b, c));

        /// <summary>XLA's float32 <c>sign</c>: a NaN stays itself, otherwise <c>copysign(x != 0 ? 1 : 0, x)</c>, so <c>sign(-0.0)</c> is <c>-0.0</c>.</summary>
        /// <param name="x">A flushed value.</param>
        /// <returns>-1, -0, 0, 1 or the NaN.</returns>
        internal static float Sign(float x) => float.IsNaN(x) ? x : MathF.CopySign(x != 0f ? 1f : 0f, x);

        /// <summary>XLA's float32 <c>maximum</c>: a NaN operand wins (the first NaN), and <c>+0</c> is above <c>-0</c> (IEEE 754-2019's maximum).</summary>
        /// <param name="a">A flushed value.</param>
        /// <param name="b">A flushed value.</param>
        /// <returns>The larger.</returns>
        internal static float Max(float a, float b) {
            if (float.IsNaN(a))
                return a;
            if (float.IsNaN(b))
                return b;
            if (a == b)
                return float.IsNegative(a) ? b : a;
            return a > b ? a : b;
        }

        /// <summary>XLA's float32 <c>minimum</c>: a NaN operand wins (the first NaN), and <c>-0</c> is below <c>+0</c>.</summary>
        /// <param name="a">A flushed value.</param>
        /// <param name="b">A flushed value.</param>
        /// <returns>The smaller.</returns>
        internal static float Min(float a, float b) {
            if (float.IsNaN(a))
                return a;
            if (float.IsNaN(b))
                return b;
            if (a == b)
                return float.IsNegative(a) ? a : b;
            return a < b ? a : b;
        }

        /// <summary>
        ///     XLA's float32 <c>remainder</c>: C's <c>fmodf</c>, exact, with the dividend's sign (JAX's floor-modulo fix-up is
        ///     the caller's, as it is a separate select in the program).
        /// </summary>
        /// <param name="a">A flushed dividend.</param>
        /// <param name="b">A flushed divisor.</param>
        /// <returns>The remainder.</returns>
        internal static float Rem(float a, float b) => F(a % b);

        /// <summary>XLA's float32 <c>sine</c> (<c>SinCosF32</c>), within 2^-19 ulp before its one rounding; inputs flushed first, the result flushed.</summary>
        /// <param name="x">The angle.</param>
        /// <returns>sin(x) as XLA computes it.</returns>
        internal static float Sin(float x) => F(SinCos(F(x), false));

        /// <summary>XLA's float32 <c>cosine</c> (<c>SinCosF32</c>); inputs flushed first, the result flushed.</summary>
        /// <param name="x">The angle.</param>
        /// <returns>cos(x) as XLA computes it.</returns>
        internal static float Cos(float x) => F(SinCos(F(x), true));

        /// <summary>
        ///     The real part of XLA's complex64 <c>sign</c>, <c>z / |z|</c>, for <c>z = re + i·im</c>: what a jitted
        ///     <c>jnp.sign</c> of a complex64 value yields in its real part, without a complex type. <c>|z|</c> is complex64's
        ///     <c>abs</c> as XLA compiles it, <c>max(|re|, |im|) * sqrt(fma(r, r, 1))</c> with <c>r = min / max</c>, a NaN result
        ///     replaced by <c>min</c> (so <c>|0| = 0</c> and <c>|inf + inf·i| = inf</c>), every step float32 and flushed; the sign
        ///     is <c>re</c> itself (a zero) when <c>|z|</c> is 0.
        /// </summary>
        /// <param name="re">The real part, flushed.</param>
        /// <param name="im">The imaginary part, flushed.</param>
        /// <returns>The sign's real part: in [-1, 1] for finite parts; 0 for a finite real part with an infinite imaginary one; NaN for a NaN part or an infinite real one.</returns>
        /// <remarks>
        ///     <para>
        ///     Measured against JAX 0.12.1 (DR-132): 23,000 jitted CartPole steps with complex actions over magnitudes 1e-6 to 1e6
        ///     and the edges (zero, subnormal, infinite and NaN parts, a magnitude that overflows float32) gave the same bits for
        ///     every finite result. The <c>fma</c> matters: <c>r * r + 1</c> rounded twice differed in about one step in 200. A
        ///     complex64 <c>|z|</c> overflows where a complex128 one would not (<c>3e38 + 3e38·i</c> gives an infinite magnitude
        ///     and a zero sign), as XLA's does.
        ///     </para>
        ///     <para>
        ///     Footgun: a NaN result's sign bit follows this code's operations, which can differ from XLA's machine code, so only
        ///     "NaN" is a contract there, as everywhere NaNs meet in the phys2d envs.
        ///     </para>
        ///     <para>
        ///     Reference: <see href="https://github.com/openxla/xla/blob/97b8433b3ed82b78b742f751d2c7f510e5d78d25/xla/mlir_hlo/mhlo/transforms/map_mhlo_to_scalar_op.h#L1311-L1350">xla/mlir_hlo/mhlo/transforms/map_mhlo_to_scalar_op.h</see>
        ///     (a complex <c>sign</c> becomes MLIR's <c>complex.sign</c>), lowered at the LLVM commit XLA <c>97b8433b</c> pins by
        ///     <see href="https://github.com/llvm/llvm-project/blob/c03c4571b1b00894a559a265baefe1924db73a27/mlir/lib/Conversion/ComplexToStandard/ComplexToStandard.cpp#L735-L764">mlir/lib/Conversion/ComplexToStandard/ComplexToStandard.cpp</see>
        ///     (the value itself when both parts are zero, else each part divided by the magnitude) and its
        ///     <see href="https://github.com/llvm/llvm-project/blob/c03c4571b1b00894a559a265baefe1924db73a27/mlir/lib/Conversion/ComplexToStandard/ComplexToStandard.cpp#L31-L72">computeAbs</see>.
        ///     </para>
        /// </remarks>
        internal static float ComplexSignReal(float re, float im) {
            float absRe = MathF.Abs(re), absIm = MathF.Abs(im);
            float max = Max(absRe, absIm), min = Min(absRe, absIm);
            float ratio = Div(min, max);
            // max * sqrt(1 + ratio^2), the square fused with the 1 (one rounding), as XLA's complex abs compiles.
            float abs = Mul(max, F(MathF.Sqrt(Fma(ratio, ratio, 1f))));
            // 0/0 and inf/inf make the ratio NaN: the magnitude is then min (0, or inf), as XLA's lowering selects.
            if (float.IsNaN(abs))
                abs = min;
            // MLIR's lowering tests both parts for zero; with the parts flushed, |z| is 0 exactly then (else |z| >= max).
            return abs == 0f ? re : Div(re, abs);
        }

        /// <summary>
        ///     <c>SinCosF32</c> for one lane: the reduction <c>x = n * pi/2 + r</c> in double (two parts of pi/2 below 2^12, three
        ///     below 2^28, Payne-Hanek above), the two polynomials, the quadrant's choice and sign, and one rounding to float.
        /// </summary>
        /// <param name="x">The flushed angle.</param>
        /// <param name="isCos">Whether cosine (the quadrant shifted by one) rather than sine.</param>
        /// <returns>The value before the result's flush.</returns>
        /// <remarks>
        ///     Footgun: XLA's vector variants take the 2^12 and 2^28 branches when any lane of the vector needs them, so in a
        ///     vectorized batch a lane below 2^12 can take the three-part reduction because another lane is above it. This lane
        ///     decides alone, as the scalar variant does; the results can differ only near a rounding boundary.
        /// </remarks>
        private static float SinCos(float x, bool isCos) {
            double xd = x;
            double ax = MathF.Abs(x);
            // Fmuladd everywhere: one rounding each, as LLVM's fmuladd is on an FMA machine.
            double j = Math.FusedMultiplyAdd(ax, TwoOverPi, Magic);
            double n = j - Magic;
            ulong quadrantRaw = BitConverter.DoubleToUInt64Bits(j) & 3UL;
            double r = Math.FusedMultiplyAdd(-n, F32SmallPiOver2B, Math.FusedMultiplyAdd(-n, F32SmallPiOver2A, ax));
            if (ax >= F32SmallThreshold) {
                // NaN compares false and stays on the short path; its result is NaN either way.
                double t = Math.FusedMultiplyAdd(-n, F32PiOver2A, ax);
                double u = Math.FusedMultiplyAdd(-n, F32PiOver2B, t);
                r = Math.FusedMultiplyAdd(-n, PiOver2Mid, u);
                if (ax >= F32FastThreshold && ax < double.PositiveInfinity) {
                    (ulong q, double rHi, double rLo) = PayneHanek(ax);
                    quadrantRaw = q;
                    r = rHi + rLo;
                }
            }

            double r2 = r * r;
            double sinValue = Math.FusedMultiplyAdd(r2 * r, Horner(r2, SinPoly), r);
            double cosValue = Math.FusedMultiplyAdd(r2, Horner(r2, CosPoly), 1.0);
            // ApplyQuadrant: cos is sin a quadrant on; bit 1 of the quadrant is the sign, sine also takes x's sign.
            ulong quadrant = (quadrantRaw + (isCos ? 1UL : 0UL)) & 3UL;
            double y = (quadrant & 1) != 0 ? cosValue : sinValue;
            ulong signBit = (quadrant & 2) << 62;
            if (!isCos)
                signBit ^= BitConverter.DoubleToUInt64Bits(xd) & (1UL << 63);
            y = BitConverter.UInt64BitsToDouble(BitConverter.DoubleToUInt64Bits(y) ^ signBit);
            // An infinity or NaN gives NaN (x - x), as the C code does.
            return (float)(ax < double.PositiveInfinity ? y : xd - xd);
        }

        /// <summary>Horner's rule with one rounding per step (<c>HornerPoly</c> over <c>Fmuladd</c>).</summary>
        /// <param name="x">The variable.</param>
        /// <param name="coefficients">The coefficients, highest degree first.</param>
        /// <returns>The polynomial's value.</returns>
        private static double Horner(double x, double[] coefficients) {
            double acc = coefficients[0];
            for (int i = 1; i < coefficients.Length; i++)
                acc = Math.FusedMultiplyAdd(acc, x, coefficients[i]);
            return acc;
        }

        /// <summary>Dekker's error-free sum <c>s + e = a + b</c> for <c>|a| &gt;= |b|</c> (<c>FastTwoSum</c>).</summary>
        /// <param name="a">The larger addend.</param>
        /// <param name="b">The smaller addend.</param>
        /// <returns>The rounded sum and its error.</returns>
        private static (double S, double E) FastTwoSum(double a, double b) {
            double s = a + b;
            return (s, (a - s) + b);
        }

        /// <summary>The error-free product <c>p + e = a * b</c> (<c>TwoProd</c>: <c>fmuladd(a, b, +0.0)</c>, then the FMA's error).</summary>
        /// <param name="a">A factor.</param>
        /// <param name="b">A factor.</param>
        /// <returns>The rounded product and its error.</returns>
        private static (double P, double E) TwoProd(double a, double b) {
            double p = Math.FusedMultiplyAdd(a, b, 0.0);
            return (p, Math.FusedMultiplyAdd(a, b, -p));
        }

        /// <summary>
        ///     Payne-Hanek's reduction of one finite lane at or above 2^28 (<c>PayneHanekLaneF64</c>): the double's 53-bit
        ///     significand times 128 bits of 2/pi from the table, giving the quadrant and the reduced argument as a double-word.
        /// </summary>
        /// <param name="ax">|x|, at least 2^28 and finite.</param>
        /// <returns>The quadrant (low two bits) and the reduced argument's high and low words.</returns>
        private static (ulong Quadrant, double RHi, double RLo) PayneHanek(double ax) {
            ulong bits = BitConverter.DoubleToUInt64Bits(ax);
            int exponent = (int)((bits >> 52) & 0x7ff) - 1023;
            // The significand shifted left by 2, so with e = exponent + 10 the product's binary point is at bit 64 of p2.
            ulong m = ((bits & ((1UL << 52) - 1)) | (1UL << 52)) << 2;
            int e = exponent + 10;
            int index = e >> 6;
            int shift = e & 63;

            ulong w0 = TwoOverPiTable[index], w1 = TwoOverPiTable[index + 1], w2 = TwoOverPiTable[index + 2];
            ulong hi = shift == 0 ? w0 : (w0 << shift) | (w1 >> (64 - shift));
            ulong mid = shift == 0 ? w1 : (w1 << shift) | (w2 >> (64 - shift));

            UInt128 p1 = (UInt128)m * mid;
            UInt128 p2 = (UInt128)m * hi + (p1 >> 64);
            UInt128 u128 = (p2 << 64) | (ulong)p1;
            long iHi = (long)((Int128)u128 >> 76);

            // When fewer than 14 fractional bits cancel, two table words give enough precision; otherwise fold in a third.
            long top14 = iHi >> 38;
            double fHi, fLo;
            if (top14 != 0 && top14 != -1 && top14 != -(1L << 13)) {
                long iMid = (long)((ulong)(u128 >> 24) & ((1UL << 52) - 1));
                (fHi, fLo) = FastTwoSum(iHi * Math.ScaleB(1.0, -52), iMid * Math.ScaleB(1.0, -104));
            } else {
                ulong w3 = TwoOverPiTable[index + 3];
                ulong lo = shift == 0 ? w2 : (w2 << shift) | (w3 >> (64 - shift));
                p1 += ((UInt128)m * lo) >> 64;
                p2 = (UInt128)m * hi + (p1 >> 64);
                u128 = (p2 << 64) | (ulong)p1;
                iHi = (long)((Int128)u128 >> 76);
                long iMid = (long)((ulong)(u128 >> 24) & ((1UL << 52) - 1));
                long iLo = (long)((ulong)u128 & ((1UL << 24) - 1));
                (double s1, double e1) = FastTwoSum(iMid * Math.ScaleB(1.0, -104), iLo * Math.ScaleB(1.0, -128));
                (double f0Hi, double f0Lo) = FastTwoSum(iHi * Math.ScaleB(1.0, -52), s1);
                (fHi, fLo) = FastTwoSum(f0Hi, f0Lo + e1);
            }

            ulong quadrant = (ulong)((p2 + ((UInt128)1 << 63)) >> 64) & 3UL;
            (double productHi, double productError) = TwoProd(fHi, PiOver2Hi);
            double productLo = Math.FusedMultiplyAdd(fLo, PiOver2Hi, Math.FusedMultiplyAdd(fHi, PiOver2Mid, productError));
            (double rHi, double rLo) = FastTwoSum(productHi, productLo);
            return (quadrant, rHi, rLo);
        }
    }
}
