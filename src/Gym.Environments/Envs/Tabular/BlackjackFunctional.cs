#nullable enable
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using Gym.Environments.Envs.ToyText;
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
    ///     The state of the functional Blackjack (Gymnasium's <c>EnvState</c> of <c>tabular/blackjack.py</c>), as the jitted
    ///     functions return it.
    /// </summary>
    /// <param name="DealerHand">The dealer's cards, a float32 <c>(21,)</c> array padded with zeros, the face-up card first.</param>
    /// <param name="PlayerHand">The player's cards, a float32 <c>(21,)</c> array padded with zeros.</param>
    /// <param name="DealerCards">How many cards the dealer holds, a 0-d int32 array (the next card's slot).</param>
    /// <param name="PlayerCards">How many cards the player holds, a 0-d int32 array.</param>
    /// <param name="Done">
    ///     Whether the game ended (above 0), a 0-d array of the last action's dtype as JAX computes
    ///     <c>is_bust * action + logical_not(action) * 1</c>: int32 after a reset or an int or bool action, float32 after a
    ///     float action, uint8 after a uint8 one.
    /// </param>
    /// <remarks>
    ///     A Python tuple (DR-13). The env keeps the arrays and replaces the whole state on every step; assigning a state
    ///     injects it (any number of cards: a card past slot 20 is dropped, as JAX drops an out-of-range write).
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L32">gymnasium/envs/tabular/blackjack.py</see>.</para>
    /// </remarks>
    [GymTuple]
    [PyName("EnvState")]
    public partial record BlackjackState(NDArray DealerHand, NDArray PlayerHand, NDArray DealerCards, NDArray PlayerCards, NDArray Done) : IDisposable {
        /// <summary>
        ///     Disposes the five arrays. Footgun: the env's current state is the env's (its own dispose releases it), and a state
        ///     the env replaced is left to the finalizer, since a caller may still read it; dispose only a state no one else
        ///     holds, once.
        /// </summary>
        public void Dispose() {
            DealerHand?.Dispose();
            PlayerHand?.Dispose();
            DealerCards?.Dispose();
            PlayerCards?.Dispose();
            Done?.Dispose();
        }
    }

    /// <summary>
    ///     Gymnasium's <c>BlackJackParams</c> (a <c>flax.struct.dataclass</c>): <c>natural</c> pays 1.5 for a winning natural
    ///     blackjack unless <c>sutton_and_barto</c> is set, which makes a natural against a dealer without one an automatic win.
    /// </summary>
    /// <param name="Natural">Gymnasium's <c>natural</c>, <see langword="false"/> by default.</param>
    /// <param name="SuttonAndBarto">Gymnasium's <c>sutton_and_barto</c>, <see langword="true"/> by default.</param>
    /// <remarks>
    ///     Footgun, as in Gymnasium: the env never passes its params, so its reward always plays the defaults (Sutton and
    ///     Barto's rules, <c>natural</c> ignored), whatever <c>options</c> or the functional env's <c>default_params</c> hold;
    ///     only a caller of the functional API who passes params changes the rules.
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L165">gymnasium/envs/tabular/blackjack.py</see>.</para>
    /// </remarks>
    public sealed record BlackJackParams(bool Natural = false, bool SuttonAndBarto = true) {
        /// <summary>Python's <c>repr</c> of the dataclass: <c>BlackJackParams(natural=False, sutton_and_barto=True)</c>.</summary>
        /// <returns>The text.</returns>
        public override string ToString() => $"BlackJackParams(natural={(Natural ? "True" : "False")}, sutton_and_barto={(SuttonAndBarto ? "True" : "False")})";
    }

    /// <summary>
    ///     Blackjack as pure functions (Gymnasium's <c>BlackjackFunctional</c>), the core of <see cref="BlackJackJaxEnv"/>: an
    ///     infinite deck, the player hits (1) or sticks (0), the dealer draws below 17. Every card is drawn with JAX 0.12.1's
    ///     threefry keys (<c>split(key)[0]</c>, then <c>choice(key, deck, (1,))</c>), and every function computes what
    ///     Gymnasium's jitted function returns, bit for bit, JAX's semantics written out (DR-121, DR-123).
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     The action is a 0-d number (<c>Discrete(2)</c> samples one) and is not checked, as in Gymnasium: any non-zero value
    ///     hits (<c>lax.cond</c> compares it with 0, a NaN included), and the flags and the reward follow JAX's arithmetic in the
    ///     action's dtype as jit converts it: <c>2</c> pays -2.0 on a bust, <c>-1</c> pays +1.0 and never ends,
    ///     <c>np.uint8(1)</c> pays 255.0 (JAX's <c>-1</c> as a uint8). XLA's <c>bool × x</c> is a select (a NaN hit that does not
    ///     bust leaves <c>done</c> at 0), its <c>int × x</c> a multiply (that hit's reward is NaN). A non-scalar action raises
    ///     <c>lax.cond</c>'s <c>TypeError</c>, a complex one too.
    ///     </para>
    ///     <para>
    ///     Hands are float32 <c>(21,)</c> arrays: a card goes to the slot its count names (a negative count wraps once, one past
    ///     the end is dropped), and sums add left to right in float32, as XLA's reduction does. Observations are int32
    ///     <c>(3,)</c> arrays <c>[player sum, dealer's face-up card, usable ace]</c>, float32 to int32 saturating with NaN as 0.
    ///     </para>
    ///     <para>
    ///     Footgun: as Gymnasium's, the env's reward always plays the class's default params (Sutton and Barto's rules), and the
    ///     dealer's loop never ends for an injected hand that cannot reach 17 (its cards dropped past slot 20), as JAX's
    ///     <c>while_loop</c> never would. Spaces and metadata are per instance (Gymnasium's are class attributes). Not
    ///     thread-safe.
    ///     </para>
    ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L173">gymnasium/envs/tabular/blackjack.py</see>.</para>
    /// </remarks>
    public class BlackjackFunctional : FuncEnv<BlackjackState, NDArray, NDArray, NDArray, NDArray, (Surface Screen, string DealerTopCardValueStr, string DealerTopCardSuit)?, BlackJackParams>,
        IJaxVmappable {
        /// <summary>The slots of a hand <c>initial</c> makes, Gymnasium's <c>jnp.zeros(21)</c>.</summary>
        private const int HandSlots = 21;

        /// <summary>
        ///     The batched form of one of the env's functions for <see cref="Jax.Vmap"/> (DR-134): every function row by row, the
        ///     state's five arrays each mapped over the leading axes and each row drawing with its own key, which is XLA's vmapped
        ///     program for Blackjack (measured equal on JAX 0.12.1, 300 rows over 30 steps). Params apply to every row as this
        ///     env's functions apply them (DR-135; Gymnasium's jitted and vmapped <c>reward</c> refuse traced params).
        /// </summary>
        /// <param name="function">The function in one of the env's slots.</param>
        /// <returns>The batched function, or <see langword="null"/> when <paramref name="function"/> is not the env's.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="function"/> is <see langword="null"/>.</exception>
        Delegate? IJaxVmappable.Vmap(Delegate function) =>
            JaxVmapping.Vmap(this, function, typeof(BlackjackFunctional), new JaxRowFunctions<BlackjackState, NDArray, NDArray, NDArray, NDArray, BlackJackParams>(
                InitialCore, TransitionCore, ObservationCore, RewardCore, TerminalCore, StateInfoCore, TransitionInfoCore, TransitionKernel: null));

        /// <summary>The module's <c>deck</c>'s values, which <c>choice</c> draws from.</summary>
        private static readonly int[] DeckValues = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10 };

        /// <summary>The suits <c>render_init</c> chooses the face-up card's from, in Gymnasium's order.</summary>
        private static readonly string[] Suits = { "C", "D", "H", "S" };

        /// <summary>The faces <c>render_init</c> chooses a ten's from, in Gymnasium's order.</summary>
        private static readonly string[] Faces = { "J", "Q", "K" };

        /// <summary>
        ///     Initializes the environment constants: <paramref name="options"/> set attributes by Python name first (Gymnasium's
        ///     <c>self.__dict__.update(options)</c>, so <c>{"natural": True}</c> adds an attribute nothing reads), then
        ///     <see cref="FuncEnv{TState, TObs, TAct, TReward, TTerminal, TRenderState, TParams}.DefaultParams"/> is read and the
        ///     class's spaces fill what the options left unset.
        /// </summary>
        /// <param name="options">Attribute values by Python name, or <see langword="null"/>.</param>
        /// <exception cref="AttributeError">Thrown for a read-only attribute.</exception>
        /// <exception cref="TypeError">Thrown when a value does not fit a declared attribute's type.</exception>
        public BlackjackFunctional(IReadOnlyDictionary<string, object?>? options = null) : base(options) {
            // Python's class attributes stand behind the instance's: only what the options did not set takes the class's value.
            ActionSpace ??= new Discrete(2);
            if (ObservationSpace is null) {
                // spaces.Box(low=np.array([1, 1, 0]), high=np.array([32, 11, 1]), shape=(3,), dtype=np.int32); the bounds are read, not kept.
                using NDArray low = np.array(new long[] { 1, 1, 0 });
                using NDArray high = np.array(new long[] { 32, 11, 1 });
                ObservationSpace = new Box(low, high, new Shape(3), np.int32);
            }
        }

        /// <summary>
        ///     Gymnasium's class attribute <c>metadata</c> of the functional env: <c>{"render_modes": ["rgb_array"], "render_fps":
        ///     4, "autoreseet-mode": AutoresetMode.NEXT_STEP}</c>, Gymnasium's misspelt key kept. Not the env's
        ///     (<see cref="BlackJackJaxEnv"/> has its own, at 50 frames a second).
        /// </summary>
        /// <remarks>A new dict on every read.</remarks>
        public static Metadata ClassMetadata => new() {
            [Metadata.RenderModesKey] = new List<string> { "rgb_array" },
            [Metadata.RenderFpsKey] = 4L,
            ["autoreseet-mode"] = AutoresetMode.NextStep,
        };

        /// <summary>The functional env's <c>metadata</c>, a copy of <see cref="ClassMetadata"/> unless an option set it.</summary>
        public Metadata Metadata { get; set; } = ClassMetadata;

        /// <summary>Gymnasium's module-level <c>deck</c>: 1 (ace), 2 to 9, and four tens, drawn with replacement (an infinite deck).</summary>
        public static IReadOnlyList<int> Deck => DeckValues;

        /// <summary>
        ///     Gymnasium's <c>cmp(a, b)</c>: <c>(a &gt; b).astype(int) - (a &lt; b).astype(int)</c>, 1, -1 or 0 (also for a NaN, which
        ///     compares neither way), element by element.
        /// </summary>
        /// <param name="a">The player's score.</param>
        /// <param name="b">The dealer's score.</param>
        /// <returns>A new int32 array of the operands' shape (one of them may be 0-d).</returns>
        /// <exception cref="ArgumentNullException">Thrown for a <see langword="null"/> operand.</exception>
        /// <exception cref="ValueError">Thrown for shapes that do not broadcast (neither 0-d nor equal).</exception>
        /// <exception cref="TypeError">Thrown for a complex operand, which has no order, or a dtype JAX lacks.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L42">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public static NDArray Cmp(NDArray a, NDArray b) {
            JaxArray left = JaxArray.FromNDArray(a ?? throw new ArgumentNullException(nameof(a)), "a");
            JaxArray right = JaxArray.FromNDArray(b ?? throw new ArgumentNullException(nameof(b)), "b");
            if (left.DType == JaxDType.Complex64 || right.DType == JaxDType.Complex64)
                throw new TypeError("ordering comparison not supported for complex");
            long[] shape = left.NDim == 0 ? right.Shape : right.NDim == 0 || left.Shape.SequenceEqual(right.Shape) ? left.Shape
                : throw new ValueError($"Incompatible shapes for broadcasting: shapes=[{JaxArray.PyShape(left.Shape)}, {JaxArray.PyShape(right.Shape)}]");
            int size = (int)shape.Aggregate(1L, (n, d) => n * d);
            var values = new double[size];
            for (int i = 0; i < size; i++) {
                double x = left.Real[left.NDim == 0 ? 0 : i], y = right.Real[right.NDim == 0 ? 0 : i];
                values[i] = CmpOf(x, y);
            }

            return new JaxArray(JaxDType.Int32, (long[])shape.Clone(), values).ToNDArray();
        }

        /// <summary>
        ///     Gymnasium's <c>random_card(key)</c>: <c>key = split(key)[0]</c>, then <c>choice(key, deck, shape=(1,))[0]</c>; the key
        ///     used for the draw comes back as the next one.
        /// </summary>
        /// <param name="key">The key, JAX's uint32 <c>(2,)</c> array.</param>
        /// <returns>The card (a new 0-d int32 array) and the key (a new uint32 <c>(2,)</c> array).</returns>
        /// <exception cref="TypeError">Thrown for an invalid key, with JAX's text.</exception>
        /// <exception cref="ValueError">Thrown for a batch of keys.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L47">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public static (NDArray Card, NDArray Key) RandomCard(NDArray key) {
            (uint, uint) k = JaxRandom.KeyData(key);
            int card = RandomCardOf(ref k);
            return (NDArray.Scalar(card), JaxRandom.ToArray(k));
        }

        /// <summary>Gymnasium's <c>draw_hand(key, hand)</c>: two cards into slots 0 and 1 of a copy of the hand.</summary>
        /// <param name="key">The key.</param>
        /// <param name="hand">The hand, a float32 array (another dtype is converted as jit converts it, then to float32).</param>
        /// <returns>The new hand (a new float32 array) and the next key (a new array).</returns>
        /// <exception cref="TypeError">Thrown for an invalid key, with JAX's text.</exception>
        /// <exception cref="ValueError">Thrown for a batch of keys.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L55">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public static (NDArray Hand, NDArray Key) DrawHand(NDArray key, NDArray hand) {
            (uint, uint) k = JaxRandom.KeyData(key);
            float[] cards = Hand(hand);
            DrawHandOf(ref k, cards);
            return (np.array(cards), JaxRandom.ToArray(k));
        }

        /// <summary>
        ///     Gymnasium's <c>draw_card(key, hand, index)</c>: one card into slot <paramref name="index"/> of a copy of the hand
        ///     (a negative index counts from the end once; out of range, the card is drawn and dropped, as JAX drops the write).
        /// </summary>
        /// <param name="key">The key.</param>
        /// <param name="hand">The hand, a float32 array.</param>
        /// <param name="index">The slot, a 0-d integer array.</param>
        /// <returns>The next key, the new hand and <c>index + 1</c> (int32), all new arrays.</returns>
        /// <exception cref="TypeError">Thrown for an invalid key, with JAX's text.</exception>
        /// <exception cref="ValueError">Thrown for a batch of keys.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L64">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public static (NDArray Key, NDArray Hand, NDArray Index) DrawCard(NDArray key, NDArray hand, NDArray index) {
            (uint, uint) k = JaxRandom.KeyData(key);
            float[] cards = Hand(hand);
            int slot = Count(index);
            DrawCardOf(ref k, cards, ref slot);
            return (JaxRandom.ToArray(k), np.array(cards), NDArray.Scalar(slot));
        }

        /// <summary>Gymnasium's <c>usable_ace(hand)</c>: an ace in the hand and a sum of at most 11 (so the ace can count 11).</summary>
        /// <param name="hand">The hand, a float32 array.</param>
        /// <returns>A new 0-d bool array.</returns>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L71">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public static NDArray UsableAce(NDArray hand) => NDArray.Scalar(UsableAceOf(Hand(hand)));

        /// <summary>
        ///     Gymnasium's <c>take(env_state)</c>, the hit: a card for the player into the slot its count names, the count up by
        ///     one, <c>done</c> 0 (the transition decides it).
        /// </summary>
        /// <param name="envState">The state and the key.</param>
        /// <returns>The new state (new arrays; the dealer's hand copied) and the next key.</returns>
        /// <exception cref="ArgumentNullException">Thrown when the state is <see langword="null"/>.</exception>
        /// <exception cref="TypeError">Thrown for an invalid key, with JAX's text.</exception>
        /// <exception cref="ValueError">Thrown for a batch of keys.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L76">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public static (BlackjackState State, NDArray Key) Take((BlackjackState State, NDArray Key) envState) {
            BlackjackState state = envState.State ?? throw new ArgumentNullException(nameof(envState));
            (uint, uint) key = JaxRandom.KeyData(envState.Key);
            float[] dealer = Hand(state.DealerHand), player = Hand(state.PlayerHand);
            int dealerCards = Count(state.DealerCards), playerCards = Count(state.PlayerCards);
            TakeOf(ref key, player, ref playerCards);
            return (MakeState(dealer, player, dealerCards, playerCards, NDArray.Scalar(0)), JaxRandom.ToArray(key));
        }

        /// <summary>Gymnasium's <c>dealer_stop(val)</c>: whether the dealer draws on, <c>sum_hand(val[1]) &lt; 17</c> (a name that says the opposite).</summary>
        /// <param name="val">The loop's carry: the key, the dealer's hand and its count.</param>
        /// <returns>A new 0-d bool array.</returns>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L100">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public static NDArray DealerStop((NDArray Key, NDArray Hand, NDArray Index) val) => NDArray.Scalar(SumHandOf(Hand(val.Hand)) < 17f);

        /// <summary>Gymnasium's <c>draw_card_wrapper(val)</c>: <c>draw_card(*val)</c>, the dealer's loop body.</summary>
        /// <param name="val">The key, the hand and the slot.</param>
        /// <returns>What <see cref="DrawCard"/> returns.</returns>
        /// <exception cref="TypeError">Thrown for an invalid key, with JAX's text.</exception>
        /// <exception cref="ValueError">Thrown for a batch of keys.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L105">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public static (NDArray Key, NDArray Hand, NDArray Index) DrawCardWrapper((NDArray Key, NDArray Hand, NDArray Index) val) => DrawCard(val.Key, val.Hand, val.Index);

        /// <summary>
        ///     Gymnasium's <c>notake(env_state)</c>, the stick: the dealer draws while the hand sums below 17
        ///     (<c>lax.while_loop</c>), <c>done</c> 1.
        /// </summary>
        /// <param name="envState">The state and the key.</param>
        /// <returns>The new state (new arrays) and the next key.</returns>
        /// <exception cref="ArgumentNullException">Thrown when the state is <see langword="null"/>.</exception>
        /// <exception cref="TypeError">Thrown for an invalid key, with JAX's text.</exception>
        /// <exception cref="ValueError">Thrown for a batch of keys.</exception>
        /// <remarks>
        ///     Footgun: a dealer hand that cannot reach 17 (an injected one whose count is past its last slot, so every card is
        ///     dropped) loops forever, as JAX's loop does.
        ///     <para>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L110">gymnasium/envs/tabular/blackjack.py</see>.</para>
        /// </remarks>
        public static (BlackjackState State, NDArray Key) Notake((BlackjackState State, NDArray Key) envState) {
            BlackjackState state = envState.State ?? throw new ArgumentNullException(nameof(envState));
            (uint, uint) key = JaxRandom.KeyData(envState.Key);
            float[] dealer = Hand(state.DealerHand), player = Hand(state.PlayerHand);
            int dealerCards = Count(state.DealerCards), playerCards = Count(state.PlayerCards);
            NotakeOf(ref key, dealer, ref dealerCards);
            return (MakeState(dealer, player, dealerCards, playerCards, NDArray.Scalar(1)), JaxRandom.ToArray(key));
        }

        /// <summary>Gymnasium's <c>sum_hand(hand)</c>: the cards' float32 sum (left to right), 10 more with a usable ace.</summary>
        /// <param name="hand">The hand, a float32 array.</param>
        /// <returns>A new 0-d float32 array.</returns>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L140">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public static NDArray SumHand(NDArray hand) => NDArray.Scalar(SumHandOf(Hand(hand)));

        /// <summary>Gymnasium's <c>is_bust(hand)</c>: <c>sum_hand(hand) &gt; 21</c>.</summary>
        /// <param name="hand">The hand, a float32 array.</param>
        /// <returns>A new 0-d bool array.</returns>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L145">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public static NDArray IsBust(NDArray hand) => NDArray.Scalar(IsBustOf(Hand(hand)));

        /// <summary>Gymnasium's <c>score(hand)</c>: the hand's sum, or 0 for a bust (XLA's select of <c>logical_not(bust) * sum</c>).</summary>
        /// <param name="hand">The hand, a float32 array.</param>
        /// <returns>A new 0-d float32 array.</returns>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L150">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public static NDArray Score(NDArray hand) => NDArray.Scalar(ScoreOf(Hand(hand)));

        /// <summary>
        ///     Gymnasium's <c>is_natural(hand)</c>: exactly two non-zero slots (anywhere), an ace among the cards and a ten among
        ///     them.
        /// </summary>
        /// <param name="hand">The hand, a float32 array.</param>
        /// <returns>A new 0-d bool array.</returns>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L155">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public static NDArray IsNatural(NDArray hand) => NDArray.Scalar(IsNaturalOf(Hand(hand)));

        /// <summary>
        ///     The default params (<c>get_default_params(**kwargs)</c>): <c>BlackJackParams(**kwargs)</c>, read once by the
        ///     constructor; the env's functions never receive them.
        /// </summary>
        /// <param name="kwargs">The params' fields by Python name (<c>natural</c>, <c>sutton_and_barto</c>), or <see langword="null"/>.</param>
        /// <returns>New params.</returns>
        /// <exception cref="TypeError">Thrown for another keyword, with Python's text.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L435">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public override BlackJackParams GetDefaultParams(IReadOnlyDictionary<string, object?>? kwargs = null) {
            bool natural = false, suttonAndBarto = true;
            foreach (KeyValuePair<string, object?> kwarg in kwargs ?? new Dictionary<string, object?>()) {
                switch (kwarg.Key) {
                    case "natural":
                        natural = Truthy(kwarg.Value);
                        break;
                    case "sutton_and_barto":
                        suttonAndBarto = Truthy(kwarg.Value);
                        break;
                    default:
                        throw new TypeError($"BlackJackParams.__init__() got an unexpected keyword argument '{kwarg.Key}'");
                }
            }

            return new BlackJackParams(natural, suttonAndBarto);
        }

        /// <summary>
        ///     Python's truth of a field's value, as the reward's <c>if params.natural</c> reads it (the dataclass stores whatever
        ///     it is given): <c>None</c>, zero and an empty string are false.
        /// </summary>
        /// <param name="value">The value.</param>
        /// <returns>Its truth.</returns>
        private static bool Truthy(object? value) => value switch {
            null => false,
            bool b => b,
            string s => s.Length > 0,
            NDArray array => JaxArray.PythonBool(array),
            IConvertible number => Convert.ToDouble(number, CultureInfo.InvariantCulture) != 0,
            _ => true,
        };

        /// <summary>
        ///     The initial state (<c>initial</c>): the player's two cards, then the dealer's two, each with the key the card before
        ///     it was drawn with; counts 2, <c>done</c> 0.
        /// </summary>
        /// <param name="rng">The key, JAX's uint32 <c>(2,)</c> array.</param>
        /// <param name="params">Ignored.</param>
        /// <returns>The state: new arrays the caller owns.</returns>
        /// <exception cref="TypeError">Thrown for an invalid key, with JAX's text.</exception>
        /// <exception cref="ValueError">Thrown for a batch of keys.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L279">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        protected override BlackjackState InitialCore(object? rng, BlackJackParams? @params) {
            (uint, uint) key = JaxRandom.KeyData(rng);
            var player = new float[HandSlots];
            var dealer = new float[HandSlots];
            DrawHandOf(ref key, player);
            DrawHandOf(ref key, dealer);
            return MakeState(dealer, player, 2, 2, NDArray.Scalar(0));
        }

        /// <summary>
        ///     The next state (<c>transition</c>): <c>lax.cond(action, take, notake, (state, key))</c>, then <c>done = is_bust(player)
        ///     * action + logical_not(action) * 1</c> in the action's dtype (DR-123).
        /// </summary>
        /// <param name="state">The state.</param>
        /// <param name="action">The action, a 0-d number: non-zero hits, zero sticks; <see langword="null"/> is <c>None</c>.</param>
        /// <param name="rng">The key.</param>
        /// <param name="params">Ignored.</param>
        /// <returns>The new state: new arrays the caller owns.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="state"/> is <see langword="null"/>.</exception>
        /// <exception cref="TypeError">
        ///     Thrown, with JAX's texts, for <c>None</c> (<c>cond predicate is None</c>), an action of one or more dimensions
        ///     (<c>Pred must be a scalar, got JitTracer(int32[1]) of shape (1,).</c>), a complex one (<c>Pred type must be either
        ///     boolean or number, got complex64.</c>), a dtype JAX lacks, and an invalid key.
        /// </exception>
        /// <exception cref="ValueError">Thrown for a batch of keys.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L249">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        protected override BlackjackState TransitionCore(BlackjackState state, NDArray action, object? rng, BlackJackParams? @params) {
            if (state is null)
                throw new ArgumentNullException(nameof(state));
            // lax.cond checks its predicate before it traces either branch, so these come before any key error.
            if (action is null)
                throw new TypeError("cond predicate is None");
            JaxArray a = JaxArray.FromNDArray(action, "action");
            if (a.NDim != 0)
                throw new TypeError($"Pred must be a scalar, got {a.TracerRepr()} of shape {JaxArray.PyShape(a.Shape)}.");
            if (a.DType == JaxDType.Complex64)
                throw new TypeError("Pred type must be either boolean or number, got complex64.");
            // Tracing both branches checks the key (each starts with a split), whichever runs.
            (uint, uint) key = JaxRandom.KeyData(rng);
            float[] dealer = Hand(state.DealerHand), player = Hand(state.PlayerHand);
            int dealerCards = Count(state.DealerCards), playerCards = Count(state.PlayerCards);
            // pred != 0 for a number (a NaN is not 0), the value itself for a bool.
            if (a.Real[0] != 0)
                TakeOf(ref key, player, ref playerCards);
            else
                NotakeOf(ref key, dealer, ref dealerCards);

            // note that only a bust or player action ends the round, the player can still request another card with 21 cards
            NDArray done = Done(a, IsBustOf(player));
            return MakeState(dealer, player, dealerCards, playerCards, done);
        }

        /// <summary>
        ///     The observation (<c>observation</c>): <c>[sum_hand(player), dealer[0], usable_ace(player) * 1.0]</c> converted to
        ///     int32 as XLA converts float32 (truncating, saturating, NaN as 0).
        /// </summary>
        /// <param name="state">The state.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">Ignored.</param>
        /// <returns>A new int32 <c>(3,)</c> array the caller owns.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="state"/> is <see langword="null"/>.</exception>
        /// <exception cref="IndexError">Thrown for an empty dealer's hand, JAX's text.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L302">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        protected override NDArray ObservationCore(BlackjackState state, object? rng, BlackJackParams? @params) {
            if (state is null)
                throw new ArgumentNullException(nameof(state));
            float[] player = Hand(state.PlayerHand), dealer = Hand(state.DealerHand);
            float playerSum = SumHandOf(player);
            if (dealer.Length == 0)
                throw new IndexError("index 0 is out of bounds for axis 0 with size 0");
            return np.array(new[] { JaxArray.SaturatingInt32(playerSum), JaxArray.SaturatingInt32(dealer[0]), UsableAceOf(player) ? 1 : 0 });
        }

        /// <summary>Whether the game ended (<c>terminal</c>): <c>state.done &gt; 0</c> in <c>done</c>'s dtype (a NaN is not).</summary>
        /// <param name="state">The state.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">Ignored.</param>
        /// <returns>A new bool array of <c>done</c>'s shape (0-d), which the caller owns.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="state"/> is <see langword="null"/>.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L318">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        protected override NDArray TerminalCore(BlackjackState state, object? rng, BlackJackParams? @params) {
            if (state is null)
                throw new ArgumentNullException(nameof(state));
            JaxArray done = JaxArray.FromNDArray(state.Done, "done");
            return new JaxArray(JaxDType.Bool, done.Shape, done.Real.Select(v => v > 0 ? 1.0 : 0.0).ToArray()).ToNDArray();
        }

        /// <summary>
        ///     The reward (<c>reward</c>), from the next state's hands and the action, in JAX's dtypes (DR-123): <c>0.0 +
        ///     is_bust(player) * -1 * action + logical_not(action) * cmp(score(player), score(dealer))</c>, then the params' rule:
        ///     Sutton and Barto's (the default) makes a natural against a dealer without one 1.0, <c>natural</c> alone pays 1.5
        ///     for a winning natural.
        /// </summary>
        /// <param name="state">The state before; ignored.</param>
        /// <param name="action">The action, as the transition took it, element by element when it is not 0-d.</param>
        /// <param name="nextState">The state after.</param>
        /// <param name="rng">The key; ignored.</param>
        /// <param name="params">The rules, or <see langword="null"/> for the class's defaults (what the env always plays).</param>
        /// <returns>A new array of the action's shape: float32, float16 for a float16 action, complex for a complex one.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="nextState"/> is <see langword="null"/>.</exception>
        /// <exception cref="TypeError">Thrown for <c>None</c> and for a dtype JAX lacks.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L327">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        protected override NDArray RewardCore(BlackjackState state, NDArray action, BlackjackState nextState, object? rng, BlackJackParams? @params) {
            if (nextState is null)
                throw new ArgumentNullException(nameof(nextState));
            if (action is null)
                throw new TypeError("unsupported operand type(s) for *: 'JitTracer' and 'NoneType'");
            BlackJackParams rules = @params ?? new BlackJackParams();
            float[] player = Hand(nextState.PlayerHand), dealer = Hand(nextState.DealerHand);
            bool bust = IsBustOf(player);
            int cmp = CmpOf(ScoreOf(player), ScoreOf(dealer));
            bool naturalPlayer = IsNaturalOf(player), naturalDealer = IsNaturalOf(dealer);
            JaxArray a = JaxArray.FromNDArray(action, "action");
            if (a.DType == JaxDType.Complex64)
                return ComplexReward(a, bust, cmp, rules, naturalPlayer, naturalDealer);

            // The reward's dtype: float16 for a float16 action, float32 for every other (weak float joining ints and bools).
            JaxDType rewardType = a.DType == JaxDType.Float16 ? JaxDType.Float16 : JaxDType.Float32;
            var rewards = new double[a.Size];
            for (int i = 0; i < a.Size; i++) {
                double v = a.Real[i];
                // 0.0 + is_bust(player_hand) * -1 * action, in the action's dtype before the weak float joins it.
                double x3 = a.DType switch {
                    JaxDType.Bool => (float)((bust ? -1 : 0) * (v != 0 ? 1 : 0)),
                    JaxDType.Float16 or JaxDType.Float32 => JaxArray.RoundFloat(a.DType, 0f + (float)JaxArray.RoundFloat(a.DType, (bust ? -1f : 0f) * (float)v)),
                    // The weak -1 becomes the action's integer dtype (a uint8's 255), multiplies there with wrapping, then joins
                    // the weak float as float32 (rounding beyond 2^24).
                    _ => 0f + (float)JaxArray.Wrap(a.DType, unchecked((long)JaxArray.Wrap(a.DType, bust ? -1 : 0) * (long)v)),
                };
                // + logical_not(action) * cmp(...): an int32 term the float joins.
                int y = v == 0 ? cmp : 0;
                double reward = JaxArray.RoundFloat(rewardType, (float)x3 + y);

                // in the natural setting, if the player wins with a natural blackjack, then reward is 1.5
                if (rules.Natural && !rules.SuttonAndBarto) {
                    bool condition = naturalPlayer && reward == 1;
                    // reward * logical_not(condition) is XLA's select; 1.5 * condition a weak float.
                    reward = JaxArray.RoundFloat(rewardType, (condition ? 0f : (float)reward) + (condition ? 1.5f : 0f));
                }

                // in the sutton and barto setting, if the player gets a natural blackjack and the dealer gets a non-natural
                // blackjack, the player wins. A dealer natural blackjack and a player non-natural blackjack should result in a tie.
                if (rules.SuttonAndBarto) {
                    bool condition = naturalPlayer && !naturalDealer;
                    reward = JaxArray.RoundFloat(rewardType, (condition ? 0f : (float)reward) + (condition ? 1f : 0f));
                }

                rewards[i] = reward;
            }

            return new JaxArray(rewardType, (long[])a.Shape.Clone(), rewards).ToNDArray();
        }

        /// <summary>
        ///     The render state (<c>render_init</c>): the face-up card's suit, then a ten's face, drawn from
        ///     <c>seeding.np_random(0)</c> (so every env shows the same: S and Q), and a surface of the given size. Gymnasium also
        ///     starts pygame's display here, which a surface does not need.
        /// </summary>
        /// <param name="params">Ignored.</param>
        /// <param name="kwargs">Gymnasium's <c>screen_width</c> (384) and <c>screen_height</c> (376), or <see langword="null"/> for those.</param>
        /// <returns>The surface, the face's letter and the suit's.</returns>
        /// <exception cref="TypeError">Thrown for another keyword, with Python's text.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L363">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public override (Surface Screen, string DealerTopCardValueStr, string DealerTopCardSuit)? RenderInit(BlackJackParams? @params = default, IReadOnlyDictionary<string, object?>? kwargs = null) {
            int width = 384, height = 376;
            foreach (KeyValuePair<string, object?> kwarg in kwargs ?? new Dictionary<string, object?>()) {
                switch (kwarg.Key) {
                    case "screen_width":
                        width = Convert.ToInt32(kwarg.Value, CultureInfo.InvariantCulture);
                        break;
                    case "screen_height":
                        height = Convert.ToInt32(kwarg.Value, CultureInfo.InvariantCulture);
                        break;
                    default:
                        throw new TypeError($"BlackjackFunctional.render_init() got an unexpected keyword argument '{kwarg.Key}'");
                }
            }

            (Generator rng, _) = Seeding.NpRandom(0);
            string suit = Suits[Choose(rng, Suits.Length)];
            string face = Faces[Choose(rng, Faces.Length)];
            return (new Surface(width, height), face, suit);
        }

        /// <summary>
        ///     The frame (<c>render_image</c>): the observation's values, the face-up card named <c>A</c> for an ace, the render
        ///     state's face for a ten, else its digits, and Gymnasium's pixel-art table (<see cref="BlackjackEnv.DrawTable"/>)
        ///     drawn over the render state's surface.
        /// </summary>
        /// <param name="state">The state drawn.</param>
        /// <param name="renderState">The render state, returned as it is.</param>
        /// <param name="params">Ignored.</param>
        /// <returns>The render state and the <c>(376, 384, 3)</c> uint8 frame, a new array the caller owns.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="state"/> is <see langword="null"/>.</exception>
        /// <exception cref="TypeError">Thrown when <paramref name="renderState"/> is <see langword="null"/> (Python's <c>cannot unpack non-iterable NoneType object</c>), as after the env's close.</exception>
        /// <exception cref="System.IO.FileNotFoundException">Thrown for a total or face-up value no image exists for (a negative one), as pygame's load raises.</exception>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L386">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public override ((Surface Screen, string DealerTopCardValueStr, string DealerTopCardSuit)? RenderState, NDArray Frame) RenderImage(BlackjackState state,
            (Surface Screen, string DealerTopCardValueStr, string DealerTopCardSuit)? renderState, BlackJackParams? @params = default) {
            if (renderState is not { } render)
                throw new TypeError("cannot unpack non-iterable NoneType object");
            if (state is null)
                throw new ArgumentNullException(nameof(state));
            // self.observation(state, None): the functional env's observation function, which options may have replaced.
            int playerSum, dealerCardValue, usableAce;
            using (NDArray observation = Observation(state, null)) {
                int[] values = observation.ToArray<int>();
                (playerSum, dealerCardValue, usableAce) = (values[0], values[1], values[2]);
            }

            string displayCardValue = dealerCardValue == 1 ? "A"
                : dealerCardValue == 10 ? render.DealerTopCardValueStr
                : dealerCardValue.ToString(CultureInfo.InvariantCulture);
            BlackjackEnv.DrawTable(render.Screen, playerSum, dealerCardValue, usableAce, displayCardValue + render.DealerTopCardSuit);
            return (renderState, SurfArray.ToRgbArray(render.Screen));
        }

        /// <summary>Closes the render state (<c>render_close</c>): Gymnasium quits pygame's display here; a surface holds nothing to release.</summary>
        /// <param name="renderState">The render state; ignored.</param>
        /// <param name="params">Ignored.</param>
        /// <remarks>Reference: <see href="https://github.com/Farama-Foundation/Gymnasium/blob/8ba8c3a63bb4e000b7f33923f43d292acac07be1/gymnasium/envs/tabular/blackjack.py#L420">gymnasium/envs/tabular/blackjack.py</see>.</remarks>
        public override void RenderClose((Surface Screen, string DealerTopCardValueStr, string DealerTopCardSuit)? renderState, BlackJackParams? @params = default) { }

        /// <summary><c>random_card</c> on a key in place: the key becomes <c>split(key)[0]</c>, which then draws the card.</summary>
        /// <param name="key">The key, replaced by the one the card was drawn with.</param>
        /// <returns>The card's value.</returns>
        private static int RandomCardOf(ref (uint K1, uint K2) key) {
            key = JaxRandom.Split(key)[0];
            return JaxRandom.Choice(key, DeckValues, 1)[0];
        }

        /// <summary><c>draw_card</c> in place: a card into slot <paramref name="index"/> (wrapped once if negative, dropped if out of range), the index up by one.</summary>
        /// <param name="key">The key, advanced.</param>
        /// <param name="hand">The hand, written.</param>
        /// <param name="index">The slot, incremented (int32 wrapping).</param>
        private static void DrawCardOf(ref (uint K1, uint K2) key, float[] hand, ref int index) {
            int card = RandomCardOf(ref key);
            // hand.at[index].set(new_card): JAX normalizes a negative index once, then drops a write out of range.
            long slot = index < 0 ? (long)index + hand.Length : index;
            if (slot >= 0 && slot < hand.Length)
                hand[slot] = card;
            index = unchecked(index + 1);
        }

        /// <summary><c>draw_hand</c> in place: cards into slots 0 and 1.</summary>
        /// <param name="key">The key, advanced.</param>
        /// <param name="hand">The hand, written.</param>
        private static void DrawHandOf(ref (uint K1, uint K2) key, float[] hand) {
            int first = RandomCardOf(ref key);
            if (hand.Length > 0)
                hand[0] = first;
            int second = RandomCardOf(ref key);
            if (hand.Length > 1)
                hand[1] = second;
        }

        /// <summary><c>take</c> in place: the player's card into the slot its count names, the count up by one.</summary>
        /// <param name="key">The key, advanced.</param>
        /// <param name="player">The player's hand, written.</param>
        /// <param name="playerCards">The player's count, incremented.</param>
        private static void TakeOf(ref (uint K1, uint K2) key, float[] player, ref int playerCards) {
            int slot = playerCards;
            DrawCardOf(ref key, player, ref slot);
            // new_player_cards = player_cards + 1 (draw_card's own index + 1, discarded, is the same number)
            playerCards = unchecked(playerCards + 1);
        }

        /// <summary><c>notake</c>'s loop in place: the dealer draws while the hand sums below 17.</summary>
        /// <param name="key">The key, advanced once per card.</param>
        /// <param name="dealer">The dealer's hand, written.</param>
        /// <param name="dealerCards">The dealer's count, incremented per card.</param>
        private static void NotakeOf(ref (uint K1, uint K2) key, float[] dealer, ref int dealerCards) {
            while (SumHandOf(dealer) < 17f)
                DrawCardOf(ref key, dealer, ref dealerCards);
        }

        /// <summary><c>jnp.sum(hand)</c> as XLA reduces a hand: float32 additions left to right from 0.</summary>
        /// <param name="hand">The hand.</param>
        /// <returns>The sum.</returns>
        private static float SumOf(float[] hand) {
            float sum = 0f;
            foreach (float card in hand)
                sum += card;
            return sum;
        }

        /// <summary><c>usable_ace</c>: an ace (a card equal to 1) and <c>sum + 10 &lt;= 21</c> in float32.</summary>
        /// <param name="hand">The hand.</param>
        /// <returns>Whether the ace counts 11.</returns>
        private static bool UsableAceOf(float[] hand) => hand.Any(card => card == 1f) && SumOf(hand) + 10f <= 21f;

        /// <summary><c>sum_hand</c>: the sum plus 10 for a usable ace, a float32 addition (plus 0 otherwise, as the int term adds 0).</summary>
        /// <param name="hand">The hand.</param>
        /// <returns>The total.</returns>
        private static float SumHandOf(float[] hand) => SumOf(hand) + (UsableAceOf(hand) ? 10f : 0f);

        /// <summary><c>is_bust</c>: a total over 21.</summary>
        /// <param name="hand">The hand.</param>
        /// <returns>Whether the hand is bust.</returns>
        private static bool IsBustOf(float[] hand) => SumHandOf(hand) > 21f;

        /// <summary><c>score</c>: XLA's select of the total, 0 for a bust.</summary>
        /// <param name="hand">The hand.</param>
        /// <returns>The score.</returns>
        private static float ScoreOf(float[] hand) => IsBustOf(hand) ? 0f : SumHandOf(hand);

        /// <summary><c>is_natural</c>: two non-zero slots (a NaN is non-zero), an ace and a ten among the cards.</summary>
        /// <param name="hand">The hand.</param>
        /// <returns>Whether the hand is a natural blackjack.</returns>
        private static bool IsNaturalOf(float[] hand) => hand.Count(card => card != 0f) == 2 && hand.Any(card => card == 1f) && hand.Any(card => card == 10f);

        /// <summary><c>cmp</c> of two values: 1, -1 or 0.</summary>
        /// <param name="a">The first value.</param>
        /// <param name="b">The second value.</param>
        /// <returns>The comparison.</returns>
        private static int CmpOf(double a, double b) => (a > b ? 1 : 0) - (a < b ? 1 : 0);

        /// <summary>
        ///     <c>done</c> of a 0-d action in JAX's dtypes: <c>select(bust, action, 0) + (action == 0)</c> in the action's dtype
        ///     (an int32 for a bool, whose sum with the weak int is one).
        /// </summary>
        /// <param name="a">The action as jit converted it, 0-d and not complex.</param>
        /// <param name="bust">Whether the player is bust after the move.</param>
        /// <returns>A new 0-d array of <c>done</c>'s dtype.</returns>
        private static NDArray Done(JaxArray a, bool bust) {
            double v = a.Real[0];
            int notAction = v == 0 ? 1 : 0;
            double done;
            JaxDType dtype = a.DType;
            if (dtype == JaxDType.Bool) {
                // bool * bool is a logical and; bool + weak int is an int32.
                done = (bust && v != 0 ? 1 : 0) + notAction;
                dtype = JaxDType.Int32;
            } else if (a.IsFloat) {
                // is_bust * action: XLA's select, so a NaN or an infinity that is not bust leaves 0.
                done = JaxArray.RoundFloat(dtype, (bust ? (float)v : 0f) + notAction);
            } else {
                done = JaxArray.Wrap(dtype, (bust ? (long)v : 0) + notAction);
            }

            return new JaxArray(dtype, Array.Empty<long>(), new[] { done }).ToNDArray();
        }

        /// <summary>
        ///     The reward of a complex action (only the functional API reaches one: the transition refuses it): the same
        ///     expression in complex64, each part a float32.
        /// </summary>
        /// <param name="a">The action.</param>
        /// <param name="bust">Whether the player is bust.</param>
        /// <param name="cmp">The comparison of the scores.</param>
        /// <param name="rules">The params.</param>
        /// <param name="naturalPlayer">Whether the player's hand is a natural.</param>
        /// <param name="naturalDealer">Whether the dealer's hand is a natural.</param>
        /// <returns>A new complex array of the action's shape.</returns>
        private static NDArray ComplexReward(JaxArray a, bool bust, int cmp, BlackJackParams rules, bool naturalPlayer, bool naturalDealer) {
            var real = new double[a.Size];
            var imag = new double[a.Size];
            float x1 = bust ? -1f : 0f;
            for (int i = 0; i < a.Size; i++) {
                float re = (float)a.Real[i], im = (float)a.Imag![i];
                // (x1 + 0j) * (re + im j), then 0.0 + it, then + logical_not(action) * cmp.
                float r = 0f + (x1 * re - 0f * im), j = 0f + (x1 * im + 0f * re);
                r += re == 0 && im == 0 ? cmp : 0;
                if (rules.Natural && !rules.SuttonAndBarto) {
                    bool condition = naturalPlayer && r == 1 && j == 0;
                    (r, j) = condition ? (1.5f, 0f) : (r, j);
                }

                if (rules.SuttonAndBarto) {
                    bool condition = naturalPlayer && !naturalDealer;
                    (r, j) = condition ? (1f, 0f) : (r + 0f, j + 0f);
                }

                (real[i], imag[i]) = (r, j);
            }

            return new JaxArray(JaxDType.Complex64, (long[])a.Shape.Clone(), real, imag).ToNDArray();
        }

        /// <summary>A state of new arrays: the hands as float32, the counts as 0-d int32, <paramref name="done"/> as given.</summary>
        /// <param name="dealer">The dealer's hand.</param>
        /// <param name="player">The player's hand.</param>
        /// <param name="dealerCards">The dealer's count.</param>
        /// <param name="playerCards">The player's count.</param>
        /// <param name="done">The flag, which the state takes over.</param>
        /// <returns>The state.</returns>
        private static BlackjackState MakeState(float[] dealer, float[] player, int dealerCards, int playerCards, NDArray done) =>
            new(np.array(dealer), np.array(player), NDArray.Scalar(dealerCards), NDArray.Scalar(playerCards), done);

        /// <summary>A hand's cards as float32 (a hand of another dtype converted as jit converts it, then to float32).</summary>
        /// <param name="hand">The hand.</param>
        /// <returns>A new array of the cards.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="hand"/> is <see langword="null"/>.</exception>
        private static float[] Hand(NDArray hand) {
            if (hand is null)
                throw new ArgumentNullException(nameof(hand));
            if (hand.typecode == NPTypeCode.Single)
                return hand.ToArray<float>();
            return JaxArray.FromNDArray(hand, "hand").Real.Select(v => (float)v).ToArray();
        }

        /// <summary>A count (a card slot) as int32, converted as jit converts it.</summary>
        /// <param name="count">The count, a 0-d integer array.</param>
        /// <returns>The value.</returns>
        /// <exception cref="ArgumentNullException">Thrown when <paramref name="count"/> is <see langword="null"/>.</exception>
        private static int Count(NDArray count) {
            if (count is null)
                throw new ArgumentNullException(nameof(count));
            return (int)JaxArray.FromNDArray(count, "index").Real[0];
        }

        /// <summary><c>np_random.choice(items)</c> as a position: the same bounded draw NumPy makes over a list of that length.</summary>
        /// <param name="generator">The generator.</param>
        /// <param name="count">The list's length.</param>
        /// <returns>The chosen position.</returns>
        private static int Choose(Generator generator, int count) {
            // int64 positions, as NumPy holds a list's indices; only the length decides the draw.
            using NDArray positions = np.array(Enumerable.Range(0, count).Select(i => (long)i).ToArray());
            using NDArray chosen = generator.choice(positions);
            return (int)chosen.GetAtIndex<long>(0);
        }
    }
}
