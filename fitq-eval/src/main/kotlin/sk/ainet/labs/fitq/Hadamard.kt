package sk.ainet.labs.fitq

import kotlin.math.sqrt

/** Sign vectors store one bit per element, least significant first; a set bit multiplies by -1. */
class SignBits(private val words: IntArray, val size: Int) {
    fun isNegative(i: Int): Boolean = words[i ushr 5] ushr (i and 31) and 1 == 1
    fun apply(i: Int, value: Double): Double = if (isNegative(i)) -value else value
}

/**
 * The normalized Sylvester-Hadamard transform `H_b / sqrt(b)` on each run of [block] elements of
 * [x], in place. It is its own inverse.
 */
fun hadamard(x: DoubleArray, block: Int) {
    require(block >= 1 && block and (block - 1) == 0 && x.size % block == 0) { "block $block over ${x.size} values" }
    var half = 1
    while (half < block) {
        for (start in x.indices step 2 * half) {
            for (i in start until start + half) {
                val a = x[i]
                val b = x[i + half]
                x[i] = a + b
                x[i + half] = a - b
            }
        }
        half *= 2
    }
    val norm = sqrt(block.toDouble())
    for (i in x.indices) x[i] /= norm
}
