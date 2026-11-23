#nullable enable
using System;
using System.Globalization;
using System.Linq;
using System.Numerics;
using Gym.Exceptions;
using Gym.Utils;
using NumSharp;

namespace Gym.Environments.Envs.Tabular {
    /// <summary>
    ///     The dtypes a jitted JAX function sees in X32 mode (<c>jax_enable_x64</c> off, JAX's default): NumPy's 64-bit dtypes
    ///     arrive as their 32-bit counterparts, so these ten are all there is (DR-123).
    /// </summary>
    internal enum JaxDType {
        /// <summary><c>bool</c>.</summary>
        Bool,

        /// <summary><c>int8</c>.</summary>
        Int8,

        /// <summary><c>int16</c>.</summary>
        Int16,

        /// <summary><c>int32</c>, also what int64 and Python ints become.</summary>
        Int32,

        /// <summary><c>uint8</c>.</summary>
        UInt8,

        /// <summary><c>uint16</c>.</summary>
        UInt16,

        /// <summary><c>uint32</c>, also what uint64 becomes.</summary>
        UInt32,

        /// <summary><c>float16</c>.</summary>
        Float16,

        /// <summary><c>float32</c>, also what float64 and Python floats become.</summary>
        Float32,

        /// <summary><c>complex64</c>, also what complex128 becomes.</summary>
        Complex64,
    }

    /// <summary>
    ///     An array as a jitted JAX function receives it (DR-123): jit's X32 conversion applied (int64 and uint64 wrapped to 32
    ///     bits, float64 rounded to float32, complex128 to complex64), every element held as a <see langword="double"/>, which
    ///     holds each of these dtypes' values exactly. The tabular JAX envs compute on it with JAX's semantics and convert
    ///     results back to NumSharp arrays.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     Internal, not a JAX array type: it exists so the envs' arithmetic can follow JAX's promotion and wrapping element by
    ///     element without a NumSharp array per intermediate value. Elements are in C order.
    ///     </para>
    ///     <para>
    ///     Footgun: NumSharp has no complex64, so <see cref="ToNDArray"/> returns a complex64 array as NumSharp's complex128,
    ///     holding the float32 parts; every other dtype round-trips exactly.
    ///     </para>
    ///     <para>Reference: <see href="https://docs.jax.dev/en/latest/type_promotion.html">JAX's type promotion semantics</see>.</para>
    /// </remarks>
    internal sealed class JaxArray {
        /// <summary>Creates an array from its parts, which it keeps.</summary>
        /// <param name="dtype">The JAX dtype.</param>
        /// <param name="shape">The shape; empty for a 0-d array.</param>
        /// <param name="real">The elements (the real parts of a complex array), in C order, already in the dtype's range.</param>
        /// <param name="imag">The imaginary parts of a complex64 array; <see langword="null"/> for every other dtype.</param>
        /// <exception cref="ArgumentException">Thrown when the element count is not the shape's size, or the imaginary parts do not match the dtype.</exception>
        internal JaxArray(JaxDType dtype, long[] shape, double[] real, double[]? imag = null) {
            if (shape.Aggregate(1L, (size, dim) => size * dim) != real.Length)
                throw new ArgumentException("The elements do not fill the shape.", nameof(real));
            if ((dtype == JaxDType.Complex64) != (imag is not null) || (imag is not null && imag.Length != real.Length))
                throw new ArgumentException("Only a complex64 array has imaginary parts, one per element.", nameof(imag));
            DType = dtype;
            Shape = shape;
            Real = real;
            Imag = imag;
        }

        /// <summary>The JAX dtype.</summary>
        internal JaxDType DType { get; }

        /// <summary>The shape, Python's tuple of dimensions; empty for 0-d.</summary>
        internal long[] Shape { get; }

        /// <summary>The elements in C order (a bool as 0 or 1, a complex number's real part).</summary>
        internal double[] Real { get; }

        /// <summary>A complex64 array's imaginary parts, else <see langword="null"/>.</summary>
        internal double[]? Imag { get; }

        /// <summary>The number of dimensions.</summary>
        internal int NDim => Shape.Length;

        /// <summary>The number of elements.</summary>
        internal int Size => Real.Length;

        /// <summary>Whether the dtype is an integer one (bool excluded).</summary>
        internal bool IsInteger => DType is JaxDType.Int8 or JaxDType.Int16 or JaxDType.Int32 or JaxDType.UInt8 or JaxDType.UInt16 or JaxDType.UInt32;

        /// <summary>Whether the dtype is float16 or float32.</summary>
        internal bool IsFloat => DType is JaxDType.Float16 or JaxDType.Float32;

        /// <summary>
        ///     jit's conversion of an array argument (X32 mode): the JAX dtype NumPy's dtype becomes, and the values converted as
        ///     JAX converts them (NumPy's casts: int64 and uint64 keep their low 32 bits, float64 rounds to the nearest float32,
        ///     its overflow to infinity).
        /// </summary>
        /// <param name="array">The argument.</param>
        /// <param name="argument">The argument's name in the jitted function, for the error.</param>
        /// <returns>The array as the jitted function sees it.</returns>
        /// <exception cref="TypeError">
        ///     Thrown for a dtype JAX has no counterpart of: NumSharp's own <c>Char</c> and <c>Decimal</c> and strings. JAX's
        ///     message for a string array prints the jitted function's bound method with its memory address, which no run
        ///     repeats; Gym.NET's says the same in its own words (DR-123).
        /// </exception>
        internal static JaxArray FromNDArray(NDArray array, string argument) {
            long[] shape = (long[])array.shape.Clone();
            switch (array.typecode) {
                case NPTypeCode.Boolean:
                    return new JaxArray(JaxDType.Bool, shape, array.ToArray<bool>().Select(b => b ? 1.0 : 0.0).ToArray());
                case NPTypeCode.SByte:
                    return new JaxArray(JaxDType.Int8, shape, array.ToArray<sbyte>().Select(v => (double)v).ToArray());
                case NPTypeCode.Byte:
                    return new JaxArray(JaxDType.UInt8, shape, array.ToArray<byte>().Select(v => (double)v).ToArray());
                case NPTypeCode.Int16:
                    return new JaxArray(JaxDType.Int16, shape, array.ToArray<short>().Select(v => (double)v).ToArray());
                case NPTypeCode.UInt16:
                    return new JaxArray(JaxDType.UInt16, shape, array.ToArray<ushort>().Select(v => (double)v).ToArray());
                case NPTypeCode.Int32:
                    return new JaxArray(JaxDType.Int32, shape, array.ToArray<int>().Select(v => (double)v).ToArray());
                case NPTypeCode.UInt32:
                    return new JaxArray(JaxDType.UInt32, shape, array.ToArray<uint>().Select(v => (double)v).ToArray());
                case NPTypeCode.Int64:
                    // X32: int64 keeps its low 32 bits as an int32 (2^32 + 2 is 2).
                    return new JaxArray(JaxDType.Int32, shape, array.ToArray<long>().Select(v => (double)unchecked((int)v)).ToArray());
                case NPTypeCode.UInt64:
                    return new JaxArray(JaxDType.UInt32, shape, array.ToArray<ulong>().Select(v => (double)unchecked((uint)v)).ToArray());
                case NPTypeCode.Half:
                    return new JaxArray(JaxDType.Float16, shape, array.ToArray<Half>().Select(v => (double)v).ToArray());
                case NPTypeCode.Single:
                    return new JaxArray(JaxDType.Float32, shape, array.ToArray<float>().Select(v => (double)v).ToArray());
                case NPTypeCode.Double:
                    // X32: float64 rounds to the nearest float32, as NumPy's cast does (1.0000000001 is 1.0, 1e300 infinity).
                    return new JaxArray(JaxDType.Float32, shape, array.ToArray<double>().Select(v => (double)(float)v).ToArray());
                case NPTypeCode.Complex: {
                    Complex[] values = array.ToArray<Complex>();
                    return new JaxArray(JaxDType.Complex64, shape, values.Select(v => (double)(float)v.Real).ToArray(), values.Select(v => (double)(float)v.Imaginary).ToArray());
                }
                default:
                    throw new TypeError($"Error interpreting argument to a jitted function as an abstract array. The problematic value is an array of dtype {array.typecode} and was passed to the function at path {argument}.");
            }
        }

        /// <summary>
        ///     A Python scalar as jit takes it (a weakly typed 0-d array): a .NET <see langword="bool"/> is <c>bool</c>, a .NET
        ///     integer an int32, a <see langword="double"/> or <see langword="float"/> a float32.
        /// </summary>
        /// <param name="value">The value.</param>
        /// <param name="argument">The argument's name in the jitted function, for the error.</param>
        /// <returns>The 0-d array the function sees.</returns>
        /// <exception cref="OverflowError">
        ///     Thrown for an integer outside int32, with jit's message (<c>An overflow was encountered while parsing an argument
        ///     to a jitted computation, whose argument path is action. Got &lt;class 'int'&gt; with value 2147483648</c>).
        /// </exception>
        /// <exception cref="TypeError">Thrown for anything else, which JAX cannot interpret as an array.</exception>
        internal static JaxArray FromPythonScalar(object value, string argument) {
            switch (value) {
                case bool b:
                    return new JaxArray(JaxDType.Bool, Array.Empty<long>(), new[] { b ? 1.0 : 0.0 });
                case double or float:
                    // A Python float is a weak float32: the double rounds to the nearest float32.
                    return new JaxArray(JaxDType.Float32, Array.Empty<long>(), new[] { (double)(float)Convert.ToDouble(value, CultureInfo.InvariantCulture) });
                case sbyte or byte or short or ushort or int or uint or long or ulong or BigInteger: {
                    BigInteger integer = value is BigInteger big ? big : value is ulong u ? new BigInteger(u) : new BigInteger(Convert.ToInt64(value, CultureInfo.InvariantCulture));
                    if (integer < int.MinValue || integer > int.MaxValue)
                        throw new OverflowError($"An overflow was encountered while parsing an argument to a jitted computation, whose argument path is {argument}. Got <class 'int'> with value {integer.ToString(CultureInfo.InvariantCulture)}");
                    return new JaxArray(JaxDType.Int32, Array.Empty<long>(), new[] { (double)(int)integer });
                }
                default:
                    throw new TypeError($"Error interpreting argument to a jitted function as an abstract array. The problematic value is of type {PyBuiltins.TypeRepr(value)} and was passed to the function at path {argument}.");
            }
        }

        /// <summary>
        ///     The untyped step's conversion of a .NET value into the action a jitted function receives (DR-123), with the
        ///     error jit would raise kept for later: a jitted function parses its arguments when it is called, after
        ///     <c>FunctionalJaxEnv.step</c> has split the key and read the state, so the env raises it then.
        /// </summary>
        /// <param name="action">The value given: an array, a .NET array (NumPy's array of it), a number or <see langword="bool"/> (a Python scalar), <see langword="null"/> (<c>None</c>), or anything else.</param>
        /// <param name="deferred">The error to raise at the jitted call: jit's <c>OverflowError</c> for an integer outside int32, a <c>TypeError</c> for a value JAX cannot read as an array; else <see langword="null"/>.</param>
        /// <returns>
        ///     The array the step receives: the one given, a new one for a .NET array or a Python scalar (int32 for an integer,
        ///     bool, float64 that jit then rounds to float32, complex), a placeholder 0-d array when <paramref name="deferred"/>
        ///     is set, or <see langword="null"/> for <c>None</c>. The untyped step releases any array it did not receive.
        /// </returns>
        internal static NDArray? FromPythonAction(object? action, out Exception? deferred) {
            deferred = null;
            switch (action) {
                case null:
                    return null;
                case NDArray array:
                    return array;
                case Array clr:
                    return np.array(clr);
                case bool b:
                    return NDArray.Scalar(b);
                case double d:
                    return NDArray.Scalar(d);
                case float f:
                    return NDArray.Scalar(f);
                case Complex c:
                    return NDArray.Scalar(c);
                case sbyte or byte or short or ushort or int or uint or long or ulong or BigInteger:
                    try {
                        // A Python int: jit refuses it beyond int32 rather than wrapping it as it wraps an int64 array.
                        JaxArray scalar = FromPythonScalar(action, "action");
                        return NDArray.Scalar((int)scalar.Real[0]);
                    } catch (OverflowError e) {
                        deferred = e;
                        return NDArray.Scalar(0);
                    }
                default:
                    deferred = new TypeError($"Error interpreting argument to a jitted function as an abstract array. The problematic value is of type {PyBuiltins.TypeRepr(action)} and was passed to the function at path action.");
                    return NDArray.Scalar(0);
            }
        }

        /// <summary>JAX's name of a dtype: <c>int32</c>, <c>float16</c>, <c>complex64</c>.</summary>
        /// <param name="dtype">The dtype.</param>
        /// <returns>The name.</returns>
        internal static string Name(JaxDType dtype) => dtype switch {
            JaxDType.Bool => "bool",
            JaxDType.Int8 => "int8",
            JaxDType.Int16 => "int16",
            JaxDType.Int32 => "int32",
            JaxDType.UInt8 => "uint8",
            JaxDType.UInt16 => "uint16",
            JaxDType.UInt32 => "uint32",
            JaxDType.Float16 => "float16",
            JaxDType.Float32 => "float32",
            _ => "complex64",
        };

        /// <summary>
        ///     The name of the JAX dtype jit converts a NumSharp dtype to (<c>int64</c> is <c>int32</c>), or NumPy's own name for
        ///     the dtypes JAX has no counterpart of.
        /// </summary>
        /// <param name="typecode">The NumSharp dtype.</param>
        /// <returns>The name.</returns>
        internal static string CanonicalName(NPTypeCode typecode) => typecode switch {
            NPTypeCode.Boolean => "bool",
            NPTypeCode.SByte => "int8",
            NPTypeCode.Byte => "uint8",
            NPTypeCode.Int16 => "int16",
            NPTypeCode.UInt16 => "uint16",
            NPTypeCode.Int32 or NPTypeCode.Int64 => "int32",
            NPTypeCode.UInt32 or NPTypeCode.UInt64 => "uint32",
            NPTypeCode.Half => "float16",
            NPTypeCode.Single or NPTypeCode.Double => "float32",
            NPTypeCode.Complex => "complex64",
            _ => typecode.ToString().ToLowerInvariant(),
        };

        /// <summary>A shape as Python prints the tuple: <c>()</c>, <c>(2,)</c>, <c>(2, 1, 2)</c>.</summary>
        /// <param name="shape">The dimensions.</param>
        /// <returns>The text.</returns>
        internal static string PyShape(long[] shape) => shape.Length switch {
            0 => "()",
            1 => string.Create(CultureInfo.InvariantCulture, $"({shape[0]},)"),
            _ => "(" + string.Join(", ", shape.Select(d => d.ToString(CultureInfo.InvariantCulture))) + ")",
        };

        /// <summary>The array as a jit tracer prints itself in JAX's errors: <c>JitTracer(int32[1,1])</c>.</summary>
        /// <returns>The text.</returns>
        internal string TracerRepr() => $"JitTracer({Name(DType)}[{string.Join(",", Shape.Select(d => d.ToString(CultureInfo.InvariantCulture)))}])";

        /// <summary>Python's <c>a[0]</c> on the array: the first entry along the first axis, a 0-d array for a 1-d one.</summary>
        /// <returns>The sub-array, sharing nothing with this one.</returns>
        /// <exception cref="IndexError">
        ///     Thrown for a 0-d array (<c>Too many indices: array is 0-dimensional, but 1 were indexed</c>) and for an empty
        ///     first axis (<c>index 0 is out of bounds for axis 0 with size 0</c>), JAX's texts.
        /// </exception>
        internal JaxArray First() {
            if (NDim == 0)
                throw new IndexError("Too many indices: array is 0-dimensional, but 1 were indexed");
            if (Shape[0] == 0)
                throw new IndexError("index 0 is out of bounds for axis 0 with size 0");
            long[] rest = Shape.Skip(1).ToArray();
            int count = (int)rest.Aggregate(1L, (size, dim) => size * dim);
            return new JaxArray(DType, rest, Real.Take(count).ToArray(), Imag?.Take(count).ToArray());
        }

        /// <summary>Whether element <paramref name="index"/> equals the integer <paramref name="value"/>, as <c>a == value</c> compares in the array's dtype (a NaN equals nothing, a complex number only with no imaginary part).</summary>
        /// <param name="index">The element, in C order.</param>
        /// <param name="value">The integer.</param>
        /// <returns><see langword="true"/> when equal.</returns>
        internal bool ElementEquals(int index, long value) => Real[index] == value && (Imag is null || Imag[index] == 0);

        /// <summary>The array as a new NumSharp array of its dtype and shape, which the caller owns (complex64 as complex128).</summary>
        /// <returns>The array.</returns>
        internal NDArray ToNDArray() {
            NDArray flat = DType switch {
                JaxDType.Bool => np.array(Real.Select(v => v != 0).ToArray()),
                JaxDType.Int8 => np.array(Real.Select(v => (sbyte)v).ToArray()),
                JaxDType.Int16 => np.array(Real.Select(v => (short)v).ToArray()),
                JaxDType.Int32 => np.array(Real.Select(v => (int)v).ToArray()),
                JaxDType.UInt8 => np.array(Real.Select(v => (byte)v).ToArray()),
                JaxDType.UInt16 => np.array(Real.Select(v => (ushort)v).ToArray()),
                JaxDType.UInt32 => np.array(Real.Select(v => (uint)v).ToArray()),
                JaxDType.Float16 => np.array(Real.Select(v => (Half)v).ToArray()),
                JaxDType.Float32 => np.array(Real.Select(v => (float)v).ToArray()),
                _ => np.array(Real.Select((v, i) => new Complex(v, Imag![i])).ToArray()),
            };
            if (NDim == 1)
                return flat;
            // The reshape is a view of flat's buffer, which is released here: the result is a copy of its own.
            using (flat) {
                using NDArray view = flat.reshape(new Shape(Shape));
                return view.copy();
            }
        }

        /// <summary>
        ///     An integer's value wrapped into an integer dtype's range, as XLA's integer arithmetic wraps (two's complement), or
        ///     a bool's 0 or 1.
        /// </summary>
        /// <param name="dtype">An integer dtype, or bool.</param>
        /// <param name="value">The exact value, modulo 2^64.</param>
        /// <returns>The value in the dtype.</returns>
        /// <exception cref="ArgumentOutOfRangeException">Thrown for a float or complex dtype.</exception>
        internal static double Wrap(JaxDType dtype, long value) => dtype switch {
            JaxDType.Bool => value != 0 ? 1 : 0,
            JaxDType.Int8 => unchecked((sbyte)value),
            JaxDType.Int16 => unchecked((short)value),
            JaxDType.Int32 => unchecked((int)value),
            JaxDType.UInt8 => unchecked((byte)value),
            JaxDType.UInt16 => unchecked((ushort)value),
            JaxDType.UInt32 => unchecked((uint)value),
            _ => throw new ArgumentOutOfRangeException(nameof(dtype), dtype, "Only integer dtypes wrap."),
        };

        /// <summary>A float32 value rounded to a float dtype: itself for float32, the nearest float16 for float16.</summary>
        /// <param name="dtype">float16 or float32.</param>
        /// <param name="value">The float32 result of one operation.</param>
        /// <returns>The value in the dtype, as a <see langword="double"/>.</returns>
        /// <remarks>
        ///     XLA computes float16 on the CPU in float32 and rounds the result, which is what this does; one float32 operation
        ///     on float16 operands is exact before that rounding for products and for sums of nearby magnitudes.
        /// </remarks>
        internal static double RoundFloat(JaxDType dtype, float value) => dtype == JaxDType.Float16 ? (double)(Half)value : value;

        /// <summary>
        ///     Python's <c>float(x)</c> of a jitted function's result (<c>FunctionalJaxEnv.step</c>'s <c>float(reward)</c>): the
        ///     value of a 0-d array, widened to float64 bit for bit (a NaN keeps its sign and payload).
        /// </summary>
        /// <param name="array">The result.</param>
        /// <returns>The value.</returns>
        /// <exception cref="TypeError">Thrown for an array of one or more dimensions, with JAX's text (<c>Only scalar arrays can be converted to Python scalars; got arr.ndim=1</c>).</exception>
        internal static double PythonFloat(NDArray array) {
            if (array.ndim > 0)
                throw new TypeError($"Only scalar arrays can be converted to Python scalars; got arr.ndim={array.ndim}");
            JaxArray value = FromNDArray(array, "reward");
            // A complex result keeps its real part, as NumPy's conversion does (no env path reaches one).
            return value.Real[0];
        }

        /// <summary>Python's <c>bool(x)</c> of a jitted function's 0-d result (<c>bool(terminated)</c>): whether it is non-zero.</summary>
        /// <param name="array">The result.</param>
        /// <returns>The flag.</returns>
        /// <exception cref="TypeError">Thrown for an array of one or more dimensions, with JAX's text.</exception>
        internal static bool PythonBool(NDArray array) {
            if (array.ndim > 0)
                throw new TypeError($"Only scalar arrays can be converted to Python scalars; got arr.ndim={array.ndim}");
            JaxArray value = FromNDArray(array, "terminated");
            return value.Real[0] != 0 || (value.Imag is not null && value.Imag[0] != 0);
        }

        /// <summary>
        ///     XLA's float32 to int32 conversion: truncation toward zero, saturating at the int32 range, and 0 for a NaN (measured:
        ///     a NaN hand's observation is 0, 3e9 is 2147483647). .NET 8's cast gives <c>int.MinValue</c> for both, so it is not
        ///     used.
        /// </summary>
        /// <param name="value">The float32 value.</param>
        /// <returns>The int32.</returns>
        internal static int SaturatingInt32(float value) {
            if (float.IsNaN(value))
                return 0;
            if (value >= 2147483648f)
                return int.MaxValue;
            if (value <= -2147483648f)
                return int.MinValue;
            return (int)value;
        }
    }
}
