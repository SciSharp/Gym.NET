#nullable enable
using System;
using System.Linq;
using Gym.Environments.Envs.Tabular;
using NumSharp;

namespace Gym.Environments.Envs.Phys2d {
    /// <summary>
    ///     NumPy's broadcasting, as JAX applies it to the phys2d functions' elementwise arithmetic: the shape two operands make,
    ///     and where each element of the result reads from an operand. Lets <see cref="PendulumFunctional"/> follow a state or
    ///     action with extra axes as Gymnasium's jitted functions do.
    /// </summary>
    internal static class Phys2dShapes {
        /// <summary>
        ///     The shape two operands broadcast to: aligned on the right, each pair of sizes equal or one of them 1.
        /// </summary>
        /// <param name="a">The first operand's shape.</param>
        /// <param name="b">The second operand's shape.</param>
        /// <returns>The broadcast shape.</returns>
        /// <exception cref="ValueError">Thrown for shapes that do not broadcast, with JAX's text (<c>Incompatible shapes for broadcasting: shapes=[(3,), (2,)]</c>).</exception>
        internal static long[] Broadcast(long[] a, long[] b) {
            int n = Math.Max(a.Length, b.Length);
            var result = new long[n];
            for (int i = 0; i < n; i++) {
                long da = i < n - a.Length ? 1 : a[i - (n - a.Length)];
                long db = i < n - b.Length ? 1 : b[i - (n - b.Length)];
                if (da != db && da != 1 && db != 1)
                    throw new ValueError($"Incompatible shapes for broadcasting: shapes=[{JaxArray.PyShape(a)}, {JaxArray.PyShape(b)}]");
                result[i] = da == 1 ? db : da;
            }

            return result;
        }

        /// <summary>
        ///     For each element of an array of shape <paramref name="to"/> in C order, the flat index of the element of an
        ///     operand of shape <paramref name="from"/> that broadcasting reads (axes of size 1 repeat their one element).
        /// </summary>
        /// <param name="from">The operand's shape, which broadcasts to <paramref name="to"/>.</param>
        /// <param name="to">The result's shape.</param>
        /// <returns>The source index of every result element.</returns>
        internal static int[] Map(long[] from, long[] to) {
            long size = to.Aggregate(1L, (p, d) => p * d);
            var map = new int[size];
            int offset = to.Length - from.Length;
            for (long flat = 0; flat < size; flat++) {
                // Unravel the result index, then ravel it into the operand with its size-1 axes pinned to 0.
                long rest = flat, source = 0, stride = 1;
                for (int axis = to.Length - 1; axis >= 0; axis--) {
                    long index = rest % to[axis];
                    rest /= to[axis];
                    int sourceAxis = axis - offset;
                    if (sourceAxis < 0)
                        continue;
                    long dim = from[sourceAxis];
                    source += (dim == 1 ? 0 : index) * stride;
                    stride *= dim;
                }

                map[flat] = (int)source;
            }

            return map;
        }

        /// <summary>The number of elements of a shape.</summary>
        /// <param name="shape">The shape.</param>
        /// <returns>The product of its sizes (1 for a 0-d shape).</returns>
        internal static int Size(long[] shape) => (int)shape.Aggregate(1L, (p, d) => p * d);

        /// <summary>A new float32 array of the given shape over the values (C order).</summary>
        /// <param name="values">The values.</param>
        /// <param name="shape">The shape; empty for a 0-d array.</param>
        /// <returns>The array, which the caller owns.</returns>
        internal static NDArray ToArray(float[] values, long[] shape) {
            if (shape.Length == 0)
                return NDArray.Scalar(values[0]);
            // The reshape views the flat array's buffer, released here: the caller gets a copy of its own.
            using NDArray flat = np.array(values);
            using NDArray view = flat.reshape(new Shape(shape));
            return view.copy();
        }
    }
}
