#nullable enable
using System;
using System.Globalization;
using System.Numerics;
using Gym.Environments.Envs.Tabular;
using Gym.Utils;
using NumSharp;

namespace Gym.Environments.Envs.Phys2d {
    /// <summary>
    ///     How the phys2d params and render functions read the keyword values they are given, as Python reads the values its
    ///     dataclasses store: the truth of a flag, the integer of a screen size.
    /// </summary>
    internal static class Phys2dValues {
        /// <summary>Python's truth of a value: <c>None</c>, zero and an empty string are false, anything else true.</summary>
        /// <param name="value">The value.</param>
        /// <returns>Its truth.</returns>
        /// <exception cref="ValueError">Thrown for an array of more than one element, whose truth Python refuses.</exception>
        internal static bool Truthy(object? value) => value switch {
            null => false,
            bool b => b,
            string s => s.Length > 0,
            NDArray array => JaxArray.PythonBool(array),
            IConvertible number => Convert.ToDouble(number, CultureInfo.InvariantCulture) != 0,
            _ => true,
        };

        /// <summary>
        ///     The integer a screen size stands for: an integer as it is, a float truncated toward zero as pygame truncates a
        ///     size, and an integer outside <see langword="int"/> refused.
        /// </summary>
        /// <param name="value">The value.</param>
        /// <returns>The integer.</returns>
        /// <exception cref="TypeError">Thrown for <see langword="null"/> or a value that is not a number.</exception>
        /// <exception cref="OverflowError">Thrown for a value outside <see langword="int"/>, or an infinity.</exception>
        /// <exception cref="ValueError">Thrown for NaN.</exception>
        internal static int Integer(object? value) {
            BigInteger integer = value switch {
                null => throw new TypeError("'NoneType' object cannot be interpreted as an integer"),
                BigInteger big => big,
                float or double or decimal => PyBuiltins.Int(Convert.ToDouble(value, CultureInfo.InvariantCulture)),
                IConvertible number => new BigInteger(Convert.ToInt64(number, CultureInfo.InvariantCulture)),
                _ => throw new TypeError($"{PyBuiltins.TypeRepr(value)} object cannot be interpreted as an integer"),
            };
            if (integer < int.MinValue || integer > int.MaxValue)
                throw new OverflowError("Python int too large to convert to C int");
            return (int)integer;
        }
    }
}
