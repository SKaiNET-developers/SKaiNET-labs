package sk.ainet.labs.fitq

private val K0 = intArrayOf(0xA4B0A0D3.toInt(), 0x56A38BFB, 0x67BC822D, 0xED744423.toInt())
private val K1 = intArrayOf(0xCA260199.toInt(), 0xE0A3BAE7.toInt(), 0x30541CA5, 0x6764AA37)

private const val LOW_NIBBLES = 0x0F0F0F0F
private const val LOW_PAIRS = 0x03030303

/**
 * The scalar reference decoder for one trellis ring (FORMAT.md §2.1 and §3), for all 15 codes.
 *
 * It decodes to the unsigned code values `q`, which every kernel shares. Scaling is a separate step
 * ([dequantize]), because `unit` and the row scale belong to the weight and not to the code.
 */
object RingDecoder {

    /** Whether [code] can store a ring of [values] values: a full tile is 256, a table row's tail is less. */
    fun isValidRing(code: FitqCode, values: Int): Boolean {
        if (values !in 1..256 || values % 32 != 0 || values % code.lanes != 0) return false
        val steps = values / code.lanes
        return steps % 4 == 0 && steps * code.coarseBits >= code.stateBits
    }

    /**
     * Whether every unused bit of the ring at [offset] is zero, as the format requires. Only the last
     * coarse word can have any: codes with fine bits have 4 lanes, and a ring is a multiple of 32
     * values, so their fine words are always full groups of 8 steps.
     */
    fun padBitsAreZero(code: FitqCode, words: IntArray, offset: Int, values: Int): Boolean {
        val steps = values / code.lanes
        val coarse = code.coarseWords(values)
        val coarsePad = 32 * coarse - steps * code.coarseBits
        return coarsePad == 0 || words[offset + coarse - 1] and ((1 shl coarsePad) - 1) == 0
    }

    /** Decode the ring of [values] values at [offset] of [words] into [out]. */
    fun decode(code: FitqCode, words: IntArray, offset: Int, values: Int, out: ByteArray, outOffset: Int = 0) {
        require(isValidRing(code, values)) { "${code.wireName} cannot store a ring of $values values" }
        val steps = values / code.lanes
        val fineOffset = offset + code.coarseWords(values)
        val ringBits = steps * code.coarseBits
        val stateMask = if (code.stateBits == 32) -1 else (1 shl code.stateBits) - 1

        // The window of step t ends at bit (t + 1) * coarseBits. The ring is circular, so the window
        // before step 0 is the last stateBits bits of the ring.
        var state = bits(words, offset, ringBits - code.stateBits, code.stateBits)
        for (t in 0 until steps) {
            state = ((state shl code.coarseBits) or bits(words, offset, t * code.coarseBits, code.coarseBits)) and stateMask
            val a = state * K0[t and 3]
            val b = state * K1[t and 3]
            val fine = fineLanes(code.fineBits, words, fineOffset, t)
            for (quad in 0 until code.lanes / 4) {
                val coarse = coarseLanes(code.family, a, b, quad)
                for (lane in 0 until 4) {
                    val c = coarse ushr (8 * lane) and 0xFF
                    val f = fine ushr (8 * lane) and 0xFF
                    out[outOffset + t * code.lanes + 4 * quad + lane] = (code.coarseScale * c + code.fineStep * f).toByte()
                }
            }
        }
    }

    /** `((q - centre) * unit) * rowScale`, in the FP32 order the format fixes. */
    fun dequantize(q: Byte, centre: Float, unit: Float, rowScale: Float): Float =
        ((q.toInt() and 0xFF).toFloat() - centre) * unit * rowScale

    /** [count] bits starting at bit [from] of the ring; bit 0 is the most significant bit of the first word. */
    private fun bits(words: IntArray, offset: Int, from: Int, count: Int): Int {
        val word = offset + (from ushr 5)
        val shift = from and 31
        val high = words[word].toLong() and 0xFFFFFFFFL
        val low = if (shift + count > 32) words[word + 1].toLong() and 0xFFFFFFFFL else 0L
        return (((high shl 32) or low) shl shift ushr (64 - count)).toInt()
    }

    private fun coarseLanes(family: CodeFamily, a: Int, b: Int, quad: Int): Int = when (family) {
        CodeFamily.V16_LIN -> a ushr (2 * quad) and LOW_PAIRS
        CodeFamily.V16_TERN -> (a - (a ushr 1 and 0x55555555)) ushr (2 * quad) and LOW_PAIRS
        CodeFamily.U4_V8 -> a ushr (4 * quad) and LOW_NIBBLES
        CodeFamily.Q2 -> nibbleSum(if (quad == 0) a else b)
        CodeFamily.Q3 -> nibbleSum(a) + (b and LOW_NIBBLES)
        CodeFamily.Q4 -> nibbleSum(a) + nibbleSum(b)
    }

    /** Low plus high nibble of each byte: `x - 15 * high` equals `low + high` per byte. */
    private fun nibbleSum(x: Int): Int = x - 15 * (x ushr 4 and LOW_NIBBLES)

    /** The fine value of each of the four lanes of step [t], one per byte. */
    private fun fineLanes(fineBits: Int, words: IntArray, offset: Int, t: Int): Int = when (fineBits) {
        0 -> 0
        1 -> words[offset + (t shr 3)] ushr (t and 7) and 0x01010101
        2 -> words[offset + (t shr 2)] ushr (2 * (t and 3)) and LOW_PAIRS
        3 -> {
            val group = offset + 3 * (t shr 3)
            when (val s = t and 7) {
                // Steps 6 and 7 are spread over the top two bits of the group's three words.
                6 -> (words[group] ushr 6 and LOW_PAIRS) or (words[group + 1] ushr 4 and 0x04040404)
                7 -> (words[group + 1] ushr 7 and 0x01010101) or (words[group + 2] ushr 5 and 0x06060606)
                else -> words[group + (s shr 1)] ushr (3 * (s and 1)) and 0x07070707
            }
        }
        else -> words[offset + (t shr 1)] ushr (4 * (t and 1)) and LOW_NIBBLES
    }
}
