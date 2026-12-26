package sk.ainet.labs.fitq

/** How a code turns the two hashed words of a trellis step into byte lanes (FORMAT.md §2.1). */
enum class CodeFamily { V16_LIN, V16_TERN, U4_V8, Q2, Q3, Q4 }

/**
 * The 15 codes of FITQ 2.0 (FORMAT.md §2). A code name fixes everything here for good; the step
 * size `unit` is not part of it, because a decoder must use the one stored with the weight.
 *
 * @property lanes `V`, the values per trellis step
 * @property stateBits `L`, the width of the circular window a step reads
 * @property coarseBits `kS_c`, the bits each step advances the window by
 * @property fineBits `f_bits`, the extra bits per value stored in the planar fine words
 */
enum class FitqCode(
    val wireName: String,
    val family: CodeFamily,
    val lanes: Int,
    val stateBits: Int,
    val coarseBits: Int,
    val fineBits: Int,
    val coarseScale: Int,
    val fineStep: Int,
    val centre: Float,
) {
    FQ0P5("fq0p5", CodeFamily.V16_LIN, 16, 32, 8, 0, 1, 0, 1.5f),
    FQ0P75("fq0p75", CodeFamily.V16_TERN, 16, 32, 12, 0, 1, 0, 1.0f),
    FQ1("fq1", CodeFamily.U4_V8, 8, 32, 8, 0, 1, 0, 7.5f),
    FQ1P25("fq1p25", CodeFamily.Q2, 8, 32, 10, 0, 1, 0, 15.0f),
    FQ1P5("fq1p5", CodeFamily.Q2, 8, 32, 12, 0, 1, 0, 15.0f),
    FQ1P75("fq1p75", CodeFamily.Q2, 4, 32, 7, 0, 1, 0, 15.0f),
    FQ2("fq2", CodeFamily.Q3, 4, 32, 8, 0, 1, 0, 22.5f),
    FQ2P5("fq2p5", CodeFamily.Q3, 4, 32, 10, 0, 1, 0, 22.5f),
    FQ3("fq3", CodeFamily.Q2, 4, 32, 8, 1, 1, 8, 19.0f),
    FQ3P5("fq3p5", CodeFamily.Q2, 4, 24, 6, 2, 1, 4, 21.0f),
    FQ4("fq4", CodeFamily.Q3, 4, 32, 8, 2, 1, 4, 28.5f),
    FQ4P5("fq4p5", CodeFamily.Q3, 4, 32, 10, 2, 1, 4, 28.5f),
    FQ5("fq5", CodeFamily.Q3, 4, 32, 8, 3, 4, 7, 114.5f),
    FQ5P5("fq5p5", CodeFamily.Q3, 4, 24, 6, 4, 3, 4, 97.5f),
    FQ6("fq6", CodeFamily.Q4, 4, 32, 8, 4, 3, 4, 120.0f),
    ;

    /** Code values above 127 do not fit a signed byte; signed kernels use `q - 128` for these. */
    val needsSignedShift: Boolean get() = centre >= 64f

    fun coarseWords(values: Int): Int = (values / lanes * coarseBits + 31) / 32

    fun fineWords(values: Int): Int {
        val steps = values / lanes
        return when (fineBits) {
            0 -> 0
            1 -> (steps + 7) / 8
            2 -> steps / 4
            3 -> (3 * steps + 7) / 8
            else -> steps / 2
        }
    }

    /** `u32` words of a ring of [values] values; 256 values are one full tile. */
    fun ringWords(values: Int): Int = coarseWords(values) + fineWords(values)

    companion object {
        fun of(name: String): FitqCode? = entries.firstOrNull { it.wireName == name }
    }
}
