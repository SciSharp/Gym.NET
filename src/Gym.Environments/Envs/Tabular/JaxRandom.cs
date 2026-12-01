#nullable enable
using System;
using System.Globalization;
using System.Numerics;
using Gym.Utils;
using NumSharp;

namespace Gym.Environments.Envs.Tabular {
    /// <summary>
    ///     The parts of JAX's <c>jax.random</c> the tabular JAX envs draw with, inlined (DR-121): legacy threefry keys
    ///     (<c>PRNGKey</c>), <c>split</c>, and <c>choice</c> over an array through <c>randint</c>, computed as JAX 0.12.1 computes
    ///     them with its defaults (<c>jax_threefry_partitionable</c> on, <c>jax_enable_x64</c> off), so a seed gives Gymnasium's
    ///     cards bit for bit.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     A key is JAX's legacy key: two uint32 words, as <c>jax.random.PRNGKey</c> returns them in a uint32 <c>(2,)</c> array.
    ///     Internally a key is the pair <c>(K1, K2)</c>; <see cref="ToArray(ValueTuple{uint, uint})"/> (and its batch overload) and <see cref="KeyData"/> convert at the API
    ///     boundary (the envs' <c>rng</c>, the functional envs' <c>rng</c> arguments).
    ///     </para>
    ///     <para>
    ///     Footgun: the partitionable flag decides both the splits and the bits. JAX before 0.5 (or with the flag off) counts
    ///     <c>[0, 1, 2, 3]</c> through the hash and gives other keys and other cards; this class reproduces only JAX 0.12.1's
    ///     default, the version the parity stack pins (DR-122). Nothing here is public: Gym.NET's JAX surface is the two transforms of <see cref="Jax"/>.
    ///     </para>
    ///     <para>
    ///     Reference: <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/threefry2x32.py">jax/_src/random/threefry2x32.py</see>,
    ///     <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/prng.py">jax/_src/random/prng.py</see>,
    ///     <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/core.py">jax/_src/random/core.py</see>.
    ///     </para>
    /// </remarks>
    internal static class JaxRandom {
        /// <summary>Threefry's key-schedule parity constant, <c>0x1BD11BDA</c>.</summary>
        private const uint Parity = 0x1BD11BDA;

        /// <summary>The rotation distances of the even and odd groups of four rounds.</summary>
        private static readonly int[][] Rotations = { new[] { 13, 15, 26, 6 }, new[] { 17, 29, 16, 24 } };

        /// <summary>
        ///     The Threefry-2x32 hash of one counter pair under one key: 20 rounds in five groups of four, with a key injection
        ///     after each group, as JAX's unrolled lowering computes it (all arithmetic modulo 2^32).
        /// </summary>
        /// <param name="key1">The key's first word.</param>
        /// <param name="key2">The key's second word.</param>
        /// <param name="x1">The counter's first word.</param>
        /// <param name="x2">The counter's second word.</param>
        /// <returns>The two output words.</returns>
        /// <remarks>Reference: <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/threefry2x32.py#L131">jax/_src/random/threefry2x32.py (_threefry2x32_lowering)</see>.</remarks>
        internal static (uint Y1, uint Y2) Threefry2x32(uint key1, uint key2, uint x1, uint x2) {
            uint[] ks = { key1, key2, key1 ^ key2 ^ Parity };
            uint v0 = unchecked(x1 + ks[0]);
            uint v1 = unchecked(x2 + ks[1]);
            for (int group = 0; group < 5; group++) {
                foreach (int rotation in Rotations[group % 2]) {
                    v0 = unchecked(v0 + v1);
                    v1 = BitOperations.RotateLeft(v1, rotation);
                    v1 = v0 ^ v1;
                }

                // The injection after group i adds ks[(i + 1) % 3] and ks[(i + 2) % 3] + (i + 1): the unrolled form's five blocks.
                v0 = unchecked(v0 + ks[(group + 1) % 3]);
                v1 = unchecked(v1 + ks[(group + 2) % 3] + (uint)(group + 1));
            }

            return (v0, v1);
        }

        /// <summary>
        ///     <c>jax.random.PRNGKey(seed)</c> of a Python int, as JAX's X32 mode converts it: <c>np.int64(seed)</c>, then int32 by
        ///     wrapping, then <c>threefry_seed</c>, whose high word (a logical shift by 32 of an int32) is 0 and whose low word is
        ///     the int32's bits. So every seed below 2^31 gives <c>[0, seed]</c>, and 2^32 + 5 gives <c>[0, 5]</c>.
        /// </summary>
        /// <param name="seed">The seed, a Python int.</param>
        /// <returns>The key.</returns>
        /// <exception cref="OverflowError">Thrown for a seed outside int64, with NumPy's message <c>int too big to convert</c>.</exception>
        /// <remarks>Reference: <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/prng.py#L563">jax/_src/random/prng.py (random_seed)</see>, <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/threefry2x32.py#L62">threefry2x32.py (_threefry_seed)</see>.</remarks>
        internal static (uint K1, uint K2) PrngKey(BigInteger seed) {
            // np.int64(seeds): NumPy 2.4 refuses what int64 cannot hold with this text (measured, OverflowError).
            if (seed < long.MinValue || seed > long.MaxValue)
                throw new OverflowError("int too big to convert");
            // jnp.asarray of an int64 in X32 mode keeps the low 32 bits; the seed's high word is then a shift of an int32 by 32.
            return (0, unchecked((uint)(long)seed));
        }

        /// <summary>
        ///     <c>jax.random.PRNGKey(seed)</c> of a uint32 (what <c>FunctionalJaxEnv</c> draws when built): <c>[0, seed]</c>, the
        ///     uint32's logical shift by 32 being 0.
        /// </summary>
        /// <param name="seed">The seed.</param>
        /// <returns>The key.</returns>
        /// <remarks>Reference: <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/threefry2x32.py#L62">jax/_src/random/threefry2x32.py (_threefry_seed)</see>.</remarks>
        internal static (uint K1, uint K2) PrngKey(uint seed) => (0, seed);

        /// <summary>
        ///     <c>jax.random.split(key, num)</c> with <c>jax_threefry_partitionable</c> on: key <c>i</c> is the hash of the counter
        ///     <c>(0, i)</c> (the high and low words of a 64-bit iota).
        /// </summary>
        /// <param name="key">The key split.</param>
        /// <param name="num">How many keys, at least 0.</param>
        /// <returns>The new keys, in JAX's order.</returns>
        /// <exception cref="ArgumentOutOfRangeException">Thrown for a negative <paramref name="num"/>.</exception>
        /// <remarks>Reference: <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/threefry2x32.py#L325">jax/_src/random/threefry2x32.py (_threefry_split_foldlike)</see>.</remarks>
        internal static (uint K1, uint K2)[] Split((uint K1, uint K2) key, int num = 2) {
            if (num < 0)
                throw new ArgumentOutOfRangeException(nameof(num), num, "A split makes no negative number of keys.");
            var keys = new (uint, uint)[num];
            for (int i = 0; i < num; i++)
                keys[i] = Threefry2x32(key.K1, key.K2, 0, (uint)i);
            return keys;
        }

        /// <summary>
        ///     32-bit random words with <c>jax_threefry_partitionable</c> on: word <c>i</c> is the xor of the two words the hash
        ///     gives the counter <c>(0, i)</c> (<c>_raw_bits_to_random_bits</c> folding both streams into one).
        /// </summary>
        /// <param name="key">The key.</param>
        /// <param name="count">How many words.</param>
        /// <returns>The words.</returns>
        /// <remarks>Reference: <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/prng.py#L828">jax/_src/random/prng.py (_raw_bits_to_random_bits)</see>.</remarks>
        internal static uint[] RandomBits32((uint K1, uint K2) key, int count) {
            var words = new uint[count];
            for (int i = 0; i < count; i++) {
                (uint y1, uint y2) = Threefry2x32(key.K1, key.K2, 0, (uint)i);
                words[i] = y1 ^ y2;
            }

            return words;
        }

        /// <summary>
        ///     The unit floats <c>jax.random.uniform(key, (count,), float32, minval, maxval)</c> scales: each element's random
        ///     word shifted right by 9 under the exponent of 1.0 (<c>bits &gt;&gt; 9 | 0x3F800000</c>), minus 1, so a float in
        ///     [0, 1) carrying 23 random bits. The subtraction is exact, and nothing here is subnormal.
        /// </summary>
        /// <param name="key">The key.</param>
        /// <param name="count">How many floats (the shape's size).</param>
        /// <returns>The floats.</returns>
        /// <remarks>
        ///     The caller computes <c>max(minval, floats * (maxval - minval) + minval)</c> itself, because whether that
        ///     multiply-add is fused belongs to the compiled program that called <c>uniform</c> (it is, in every phys2d program
        ///     measured, DR-151).
        ///     Reference: <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/core.py#L737">jax/_src/random/core.py (_uniform)</see>.
        /// </remarks>
        internal static float[] UniformUnit((uint K1, uint K2) key, int count) {
            uint[] words = RandomBits32(key, count);
            var floats = new float[count];
            for (int i = 0; i < count; i++)
                floats[i] = BitConverter.UInt32BitsToSingle((words[i] >> 9) | 0x3F800000u) - 1f;
            return floats;
        }

        /// <summary>
        ///     <c>jax.random.randint(key, (count,), minval, maxval)</c> for int32: the key split in two, a word from each, and the
        ///     pair reduced modulo the span through JAX's <c>2^32 % span</c> multiplier (biased when the span is not a power of
        ///     two, as JAX's is).
        /// </summary>
        /// <param name="key">The key.</param>
        /// <param name="count">How many values.</param>
        /// <param name="minval">The inclusive lower bound.</param>
        /// <param name="maxval">The exclusive upper bound; at or below <paramref name="minval"/> every value is <paramref name="minval"/>.</param>
        /// <returns>The values.</returns>
        /// <remarks>Reference: <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/core.py#L912">jax/_src/random/core.py (_randint)</see>.</remarks>
        internal static int[] RandInt((uint K1, uint K2) key, int count, int minval, int maxval) {
            (uint K1, uint K2)[] halves = Split(key);
            uint[] higher = RandomBits32(halves[0], count);
            uint[] lower = RandomBits32(halves[1], count);
            // span = maxval - minval in uint32, 1 when maxval <= minval (JAX's issue 222: minval is then always returned).
            uint span = maxval <= minval ? 1u : unchecked((uint)maxval - (uint)minval);
            // multiplier = (2^16 % span)^2 % span, 2^32 % span without overflowing 32 bits.
            uint multiplier = (1u << 16) % span;
            multiplier = unchecked(multiplier * multiplier) % span;
            var values = new int[count];
            for (int i = 0; i < count; i++) {
                uint offset = unchecked(higher[i] % span * multiplier + lower[i] % span);
                offset %= span;
                values[i] = unchecked(minval + (int)offset);
            }

            return values;
        }

        /// <summary>
        ///     <c>jax.random.choice(key, a, shape=(count,))</c> with replacement and no weights: <c>a[randint(key, (count,), 0,
        ///     len(a))]</c>.
        /// </summary>
        /// <param name="key">The key.</param>
        /// <param name="a">The values chosen from, at least one.</param>
        /// <param name="count">How many draws.</param>
        /// <returns>The chosen values.</returns>
        /// <exception cref="ValueError">Thrown for an empty <paramref name="a"/>, with JAX's message.</exception>
        /// <remarks>Reference: <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/core.py#L1108">jax/_src/random/core.py (choice)</see>.</remarks>
        internal static int[] Choice((uint K1, uint K2) key, int[] a, int count) {
            if (count == 0)
                return Array.Empty<int>();
            if (a.Length == 0)
                throw new ValueError("a must be greater than 0 unless no samples are taken");
            int[] indices = RandInt(key, count, 0, a.Length);
            var chosen = new int[count];
            for (int i = 0; i < count; i++)
                chosen[i] = a[indices[i]];
            return chosen;
        }

        /// <summary>A key as JAX's legacy key array: a new uint32 <c>(2,)</c> array the caller owns.</summary>
        /// <param name="key">The key.</param>
        /// <returns>The array.</returns>
        internal static NDArray ToArray((uint K1, uint K2) key) => np.array(new[] { key.K1, key.K2 });

        /// <summary>
        ///     Keys as JAX's split returns them: a new uint32 <c>(n, 2)</c> array, one key per row, which a vmapped function maps
        ///     over (one key per env).
        /// </summary>
        /// <param name="keys">The keys.</param>
        /// <returns>The array, which the caller owns.</returns>
        internal static NDArray ToArray((uint K1, uint K2)[] keys) {
            var values = new uint[keys.Length, 2];
            for (int i = 0; i < keys.Length; i++) {
                values[i, 0] = keys[i].K1;
                values[i, 1] = keys[i].K2;
            }

            return np.array(values);
        }

        /// <summary>
        ///     Reads a key as <c>jax.random</c>'s functions check one (<c>_check_prng_key</c>, its key data's checks in their
        ///     order, then <c>split</c>'s single-key rule): a uint32 array of shape <c>(2,)</c>. Anything else raises the error JAX
        ///     raises for it.
        /// </summary>
        /// <param name="key">The key: a uint32 <c>(2,)</c> array, as JAX's legacy keys are.</param>
        /// <param name="function">The <c>jax.random</c> function whose single-key check runs (<c>split</c>), for its message.</param>
        /// <returns>The key's words.</returns>
        /// <exception cref="TypeError">
        ///     Thrown for a value that is no array or number (<c>unexpected PRNG key type &lt;class 'NoneType'&gt;</c>); a number
        ///     or 0-d array (<c>JAX encountered invalid PRNG key data: expected key_data.ndim &gt;= 1; got ndim=0</c>); an array
        ///     whose last axis is not 2 (JAX's text then prints its key implementation's functions with their memory addresses,
        ///     which no run repeats; Gym.NET prints the same text with the implementation's name instead); and an array whose
        ///     dtype is not uint32 (<c>JAX encountered invalid PRNG key data: expected key_data.dtype = uint32; got
        ///     dtype=int32</c>, the dtype as jit converts it).
        /// </exception>
        /// <exception cref="ValueError">Thrown for a batch of keys (<c>split accepts a single key, but was given a key array of shape (3, 2) != (). Use jax.vmap for batching.</c>).</exception>
        /// <remarks>Reference: <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/core.py#L97">jax/_src/random/core.py (_check_prng_key)</see>, <see href="https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/random/prng.py#L136">prng.py (_check_prng_key_data)</see>.</remarks>
        internal static (uint K1, uint K2) KeyData(object? key, string function = "split") {
            if (key is not NDArray array) {
                // A Python number is array-like: jit makes it a 0-d array, which fails the key data's first check.
                if (key is bool or sbyte or byte or short or ushort or int or uint or long or ulong or float or double or Half or BigInteger)
                    throw new TypeError("JAX encountered invalid PRNG key data: expected key_data.ndim >= 1; got ndim=0");
                throw new TypeError($"unexpected PRNG key type {PyBuiltins.TypeRepr(key)}");
            }

            // _check_prng_key_data's order: the rank, the trailing shape, then the dtype.
            if (array.ndim == 0)
                throw new TypeError("JAX encountered invalid PRNG key data: expected key_data.ndim >= 1; got ndim=0");
            if (array.shape[array.ndim - 1] != 2)
                throw new TypeError($"JAX encountered invalid PRNG key data: expected key_data.shape to end with (2,); got shape={JaxArray.PyShape(array.shape)} for impl=threefry2x32");
            if (array.typecode != NPTypeCode.UInt32)
                throw new TypeError($"JAX encountered invalid PRNG key data: expected key_data.dtype = uint32; got dtype={JaxArray.CanonicalName(array.typecode)}");
            if (array.ndim > 1)
                throw new ValueError($"{function} accepts a single key, but was given a key array of shape {JaxArray.PyShape(array.shape)} != (). Use jax.vmap for batching.");
            uint[] words = array.ToArray<uint>();
            return (words[0], words[1]);
        }

        /// <summary>A key's text as NumPy prints a uint32 pair, for messages and tests: <c>[928981903, 3453687069]</c>.</summary>
        /// <param name="key">The key.</param>
        /// <returns>The text.</returns>
        internal static string Format((uint K1, uint K2) key) =>
            string.Create(CultureInfo.InvariantCulture, $"[{key.K1}, {key.K2}]");
    }
}
