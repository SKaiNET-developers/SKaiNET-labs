package sk.ainet.labs.fitq

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class RingDecoderTest {

    private fun words(code: FitqCode, values: Int) = IntArray(code.ringWords(values)) { i ->
        val digest = MessageDigest.getInstance("SHA-256").digest("fitq-eval:${code.wireName}:$values:$i".encodeToByteArray())
        ByteBuffer.wrap(digest).order(ByteOrder.LITTLE_ENDIAN).getInt()
    }.also { w ->
        val steps = values / code.lanes
        val coarse = code.coarseWords(values)
        val pad = 32 * coarse - steps * code.coarseBits
        w[coarse - 1] = w[coarse - 1] and (-1 shl pad)
    }

    @Test
    fun `every code and ring length matches FITQ's independent reader`() {
        val lines = checkNotNull(javaClass.getResource("/ring-vectors.txt")).readText().lines().filter { it.isNotBlank() && it[0] != '#' }
        val covered = lines.map { line ->
            val (name, length, sha) = line.split(' ')
            val code = checkNotNull(FitqCode.of(name))
            val values = length.toInt()
            val words = words(code, values)
            assertTrue(RingDecoder.isValidRing(code, values) && RingDecoder.padBitsAreZero(code, words, 0, values), line)
            val q = ByteArray(values).also { RingDecoder.decode(code, words, 0, values, it) }
            assertEquals(sha, sha256(q), "$name with $values values")
            code to values
        }
        val allowed = FitqCode.entries.flatMap { c -> (1..256).filter { RingDecoder.isValidRing(c, it) }.map { c to it } }
        assertEquals(allowed.toSet(), covered.toSet())
    }

    @Test
    fun `non-zero pad bits are found`() {
        // The cases of FITQ's check_spec_20.py: fq2p5 and fq1p75 with 96 values leave 16 and 24 pad bits.
        assertFalse(RingDecoder.padBitsAreZero(FitqCode.FQ2P5, IntArray(8).also { it[7] = 1 }, 0, 96))
        assertFalse(RingDecoder.padBitsAreZero(FitqCode.FQ1P75, IntArray(6).also { it[5] = 1 }, 0, 96))
    }

    @Test
    fun `names and ring lengths outside the format are not accepted`() {
        for (name in listOf("t4", "fq7", "")) assertNull(FitqCode.of(name))
        for (values in listOf(32, 96)) assertFalse(RingDecoder.isValidRing(FitqCode.FQ0P5, values))
        assertFalse(RingDecoder.isValidRing(FitqCode.FQ5, 112))
    }
}
