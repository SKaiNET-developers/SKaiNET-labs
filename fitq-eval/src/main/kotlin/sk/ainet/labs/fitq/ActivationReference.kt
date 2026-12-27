package sk.ainet.labs.fitq

/** Block-wise INT8 activations of one token, with the block sums the factored centre needs. */
class QuantizedActivation(val values: ByteArray, val scales: FloatArray, val sums: IntArray, val blockSize: Int)

/**
 * The scalar forward pass of FORMAT.md §2.2 and §4 for rotated weights. The native kernel is tested
 * against it, so it follows the specified arithmetic and is not meant to be fast.
 */
object ActivationReference {

    /** `H diag(signs) x`, in FP64 with one rounding to FP32. */
    fun rotate(x: FloatArray, signs: SignBits, block: Int): FloatArray {
        val v = DoubleArray(x.size) { signs.apply(it, x[it].toDouble()) }
        hadamard(v, block)
        return FloatArray(v.size) { v[it].toFloat() }
    }

    /** `min(a8BlockSize, largest power of two dividing width)`; `null` is one block for the token. */
    fun blockSize(a8BlockSize: Int?, width: Int): Int =
        if (a8BlockSize == null) width else minOf(a8BlockSize, Integer.lowestOneBit(width))

    /** Round half to even after an FP32 scale; the 1e-8 floor keeps an all-zero block finite. */
    fun quantize(rotated: FloatArray, blockSize: Int): QuantizedActivation {
        require(rotated.size % blockSize == 0) { "${rotated.size} values in blocks of $blockSize" }
        val blocks = rotated.size / blockSize
        val out = QuantizedActivation(ByteArray(rotated.size), FloatArray(blocks), IntArray(blocks), blockSize)
        for (b in 0 until blocks) {
            val range = b * blockSize until (b + 1) * blockSize
            var max = 1e-8f
            for (i in range) max = maxOf(max, kotlin.math.abs(rotated[i]))
            val inverse = 127f / max
            out.scales[b] = max / 127f
            for (i in range) {
                val a = Math.rint((rotated[i] * inverse).toDouble()).toInt().coerceIn(-127, 127)
                out.values[i] = a.toByte()
                out.sums[b] += a
            }
        }
        return out
    }

    /** Integer dot products per activation block, `[rows * blocks]`. [signed] uses `q - 128`. */
    fun blockDots(codes: ByteArray, rows: Int, activation: QuantizedActivation, signed: Boolean): IntArray {
        val cols = activation.values.size
        val blocks = activation.sums.size
        val dots = IntArray(rows * blocks)
        for (r in 0 until rows) for (k in 0 until cols) {
            val u = codes[r * cols + k].toInt() and 0xFF
            dots[r * blocks + k / activation.blockSize] += (if (signed) u - 128 else u) * activation.values[k]
        }
        return dots
    }

    /**
     * `s_row * unit * (sum(scale * dot) - centre * sum(scale * blockSum))`: the centre is taken out
     * once per row and never subtracted inside the loop. Signed dots need `centre - 128`.
     */
    fun combine(dots: IntArray, activation: QuantizedActivation, rowScales: FloatArray, unit: Float, centre: Float): FloatArray {
        val blocks = activation.sums.size
        var sum = 0.0
        for (b in 0 until blocks) sum += activation.sums[b].toDouble() * activation.scales[b]
        return FloatArray(rowScales.size) { r ->
            var acc = 0.0
            for (b in 0 until blocks) acc += dots[r * blocks + b].toDouble() * activation.scales[b]
            (rowScales[r].toDouble() * unit * (acc - centre * sum)).toFloat()
        }
    }

    /** `diag(signs) H y`: back to the model's own output basis. */
    fun unrotateOutput(y: FloatArray, signs: SignBits, block: Int): FloatArray {
        val v = DoubleArray(y.size) { y[it].toDouble() }
        hadamard(v, block)
        return FloatArray(v.size) { signs.apply(it, v[it]).toFloat() }
    }
}
