package sk.ainet.labs.fitq

import java.io.ByteArrayInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Path
import java.util.zip.ZipInputStream
import kotlin.io.path.readBytes
import kotlin.io.path.toPath
import kotlin.math.abs
import kotlin.test.assertTrue

object Vectors {
    /** `vectors_v2` of Morrowmake/fitq at commit ee2a20dc32, unchanged. */
    val root: Path = checkNotNull(javaClass.getResource("/vectors_v2/EXPECTED.json")).toURI().toPath().parent
}

fun FloatArray.littleEndian(): ByteArray =
    ByteBuffer.allocate(size * 4).order(ByteOrder.LITTLE_ENDIAN).also { it.asFloatBuffer().put(this) }.array()

fun IntArray.littleEndian(): ByteArray =
    ByteBuffer.allocate(size * 4).order(ByteOrder.LITTLE_ENDIAN).also { it.asIntBuffer().put(this) }.array()

/**
 * FITQ's own tolerance for FP64-derived results: per row, the largest error is at most 2^-22 of the
 * largest reference value, and an all-zero row matches exactly.
 */
fun assertRowsClose(expected: FloatArray, actual: FloatArray, cols: Int, what: String) {
    assertTrue(expected.size == actual.size, "$what: ${actual.size} values, expected ${expected.size}")
    for (row in 0 until expected.size / cols) {
        var error = 0.0
        var max = 0.0
        for (i in row * cols until (row + 1) * cols) {
            error = maxOf(error, abs(expected[i].toDouble() - actual[i]))
            max = maxOf(max, abs(expected[i].toDouble()))
        }
        assertTrue(error <= max / (1 shl 22), "$what: row $row is off by $error, largest value $max")
    }
}

/** The arrays of an `.npz`, as far as these vectors need them: C order, `f4`, `i4` and `i1`. */
class Npz(path: Path) {
    private val entries: Map<String, ByteArray> = buildMap {
        ZipInputStream(ByteArrayInputStream(path.readBytes())).use { zip ->
            while (true) {
                val entry = zip.nextEntry ?: break
                put(entry.name.removeSuffix(".npy"), zip.readBytes())
            }
        }
    }

    fun floats(name: String): FloatArray = data(name, "<f4").asFloatBuffer().let { b -> FloatArray(b.remaining(), b::get) }
    fun ints(name: String): IntArray = data(name, "<i4").asIntBuffer().let { b -> IntArray(b.remaining(), b::get) }
    fun bytes(name: String): ByteArray = data(name, "|i1").let { b -> ByteArray(b.remaining()).also(b::get) }

    private fun data(name: String, type: String): ByteBuffer {
        val npy = ByteBuffer.wrap(entries.getValue(name)).order(ByteOrder.LITTLE_ENDIAN)
        check(npy.get(6).toInt() == 1) { "npy version ${npy.get(6)}" }
        val start = 10 + npy.getShort(8)
        val header = String(npy.array(), 10, start - 10, Charsets.ISO_8859_1)
        check("'descr': '$type'" in header && "'fortran_order': False" in header) { "$name: $header" }
        return npy.position(start).slice().order(ByteOrder.LITTLE_ENDIAN)
    }
}
