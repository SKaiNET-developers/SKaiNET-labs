package sk.ainet.labs.fitq

import sk.ainet.io.JvmRandomAccessSource
import sk.ainet.io.safetensors.StreamingSafeTensorInfo
import sk.ainet.io.safetensors.StreamingSafeTensorsReader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Path
import kotlin.io.path.readBytes

/**
 * A FITQ 2.0 folder, read through SKaiNET's published SafeTensors reader.
 *
 * This is the reference path of the evaluation: it reads one tensor at a time into the heap and
 * decodes it with scalar code. It answers "is decoding correct", not "is it fast". [open] checks the
 * manifest; the hash of a tensor is checked each time it is read.
 */
class FitqCheckpoint private constructor(
    val manifest: FitqManifest,
    private val readers: List<StreamingSafeTensorsReader>,
    private val index: Map<Pair<Int, String>, StreamingSafeTensorInfo>,
) : AutoCloseable {

    /** The code values of a linear weight or a lookup table, row-major, as unsigned bytes. */
    fun codes(name: String): ByteArray = codes(name, parts(name))

    /** The weight as stored, before any rotation is undone: `w~` in the format's notation. */
    fun decodeStored(name: String): FloatArray = decodeStored(name, parts(name))

    /** The weight in the model's own basis, which is what a dense checkpoint would hold. */
    fun decode(name: String): FloatArray {
        val parts = parts(name)
        val stored = decodeStored(name, parts)
        val record = manifest.tensors.getValue(name) as? LinearRecord ?: return stored
        val (rows, cols) = record.shape
        val signOut = if (record.rotOut > 1) SignBits(ints(parts.getValue("out_signs")), rows) else null

        // The format defines this in FP64 with one rounding at the end, input side first.
        val w = DoubleArray(stored.size) { stored[it].toDouble() }
        if (record.rotIn > 1) {
            val signIn = signs(record.signIn!!)
            for (r in 0 until rows) {
                val row = w.copyOfRange(r * cols, (r + 1) * cols)
                hadamard(row, record.rotIn)
                for (k in 0 until cols) w[r * cols + k] = signIn.apply(k, row[k])
            }
        }
        if (signOut != null) {
            val column = DoubleArray(rows)
            for (k in 0 until cols) {
                for (r in 0 until rows) column[r] = w[r * cols + k]
                hadamard(column, record.rotOut)
                for (r in 0 until rows) w[r * cols + k] = signOut.apply(r, column[r])
            }
        }
        return FloatArray(w.size) { w[it].toFloat() }
    }

    fun signs(name: String): SignBits = SignBits(ints(parts(name).getValue("bits")), manifest.tensors.getValue(name).shape[0])

    /** The raw little-endian bytes of an `exact` tensor. */
    fun exactBytes(name: String): ByteArray = parts(name).getValue("data")

    /** The per-row scales: FP32 for a linear weight, FP16 widened to FP32 for a lookup table. */
    fun rowScales(name: String): FloatArray = rowScales(parts(name))

    fun outSigns(name: String): SignBits = SignBits(ints(parts(name).getValue("out_signs")), manifest.tensors.getValue(name).shape[0])

    override fun close() = readers.forEach(StreamingSafeTensorsReader::close)

    private fun decodeStored(name: String, parts: Map<String, ByteArray>): FloatArray {
        val record = manifest.tensors.getValue(name)
        val q = codes(name, parts)
        val scales = rowScales(parts)
        val cols = record.shape[1]
        return when (record) {
            is PackedRecord -> FloatArray(q.size) { RingDecoder.dequantize(q[it], record.code.centre, record.unit, scales[it / cols]) }
            is PackedRowRecord -> FloatArray(q.size) { RingDecoder.dequantize(q[it], record.code.centre, record.unit, scales[it / cols]) }
            else -> FloatArray(q.size) { scales[it / cols] * ((q[it].toInt() and 0xFF) - 128).toFloat() }
        }
    }

    private fun codes(name: String, parts: Map<String, ByteArray>): ByteArray = when (val record = manifest.tensors.getValue(name)) {
        is PackedRecord -> tiles(record, ints(parts.getValue("streams")))
        is PackedRowRecord -> rows(record, ints(parts.getValue("streams")))
        is Plain8Record, is Int8RowRecord -> parts.getValue("u8")
        else -> error("'$name' has no code values")
    }

    /** Tiles of 16 x 16 values, row-major inside; the input tile is the outer index on disk. */
    private fun tiles(record: PackedRecord, words: IntArray): ByteArray {
        val (rows, cols) = record.shape
        val wordsPerTile = record.code.ringWords(256)
        val out = ByteArray(rows * cols)
        val tile = ByteArray(256)
        for (k in 0 until cols / 16) for (n in 0 until rows / 16) {
            RingDecoder.decode(record.code, words, (k * (rows / 16) + n) * wordsPerTile, 256, tile)
            for (r in 0 until 16) tile.copyInto(out, (16 * n + r) * cols + 16 * k, 16 * r, 16 * r + 16)
        }
        return out
    }

    /** Each table row stands alone: rings of 256 values, then one shorter ring for the rest. */
    private fun rows(record: PackedRowRecord, words: IntArray): ByteArray {
        val (rows, cols) = record.shape
        val out = ByteArray(rows * cols)
        var at = 0
        for (r in 0 until rows) {
            var done = 0
            while (done < cols) {
                val values = minOf(256, cols - done)
                if (!RingDecoder.padBitsAreZero(record.code, words, at, values)) refuse("tensors['${record.name}'].streams", "non-zero pad bits in row $r")
                RingDecoder.decode(record.code, words, at, values, out, r * cols + done)
                at += record.code.ringWords(values)
                done += values
            }
        }
        return out
    }

    private fun rowScales(parts: Map<String, ByteArray>): FloatArray {
        parts["s_row"]?.let { bytes ->
            val floats = little(bytes).asFloatBuffer()
            return FloatArray(floats.remaining(), floats::get)
        }
        val halves = little(parts.getValue("scale")).asShortBuffer()
        return FloatArray(halves.remaining()) { java.lang.Float.float16ToFloat(halves.get(it)) }
    }

    /** All parts of a tensor, checked against `meta.tensor_sha256`. */
    private fun parts(name: String): Map<String, ByteArray> {
        val record = manifest.tensors[name] ?: throw NoSuchElementException("no tensor '$name' in the manifest")
        val parts = record.parts.toSortedMap().mapValues { (part, stored) ->
            val info = index[record.shard to stored] ?: refuse("tensors['$name'].parts['$part']", "'$stored' is not in its shard")
            val expected = expectedPart(record, part)
            if (info.dtype != expected.first || info.shape != expected.second) {
                refuse("tensors['$name'].parts['$part']", "is ${info.dtype} ${info.shape}, expected ${expected.first} ${expected.second}")
            }
            readers[record.shard].loadTensorData(info)
        }
        val wanted = expectedParts(record)
        if (parts.keys != wanted) refuse("tensors['$name'].parts", "are ${parts.keys}, expected $wanted")
        if (sha256(*parts.values.toTypedArray()) != manifest.tensorSha256[name]) refuse("meta.tensor_sha256['$name']", "does not match the stored bytes")
        return parts
    }

    private fun expectedParts(record: FitqRecord): Set<String> = when (record) {
        is PackedRecord -> setOf("streams", "s_row")
        is Plain8Record -> setOf("u8", "s_row")
        is PackedRowRecord -> setOf("streams", "scale")
        is Int8RowRecord -> setOf("u8", "scale")
        is ExactRecord -> setOf("data")
        is SignsRecord -> setOf("bits")
    } + if (record is LinearRecord && record.rotOut > 1) setOf("out_signs") else emptySet()

    private fun expectedPart(record: FitqRecord, part: String): Pair<String, List<Long>> {
        val rows = record.shape[0]
        fun shape(vararg d: Int) = d.map(Int::toLong)
        return when (part) {
            "s_row" -> "F32" to shape(rows)
            "scale" -> "F16" to shape(rows)
            "out_signs", "bits" -> "U32" to shape((rows + 31) / 32)
            "u8" -> "U8" to shape(rows, record.shape[1])
            "data" -> (record as ExactRecord).dtype to record.shape.map(Int::toLong)
            "streams" -> "U32" to when (record) {
                is PackedRecord -> shape(record.shape[1] / 16, rows / 16, record.code.ringWords(256))
                is PackedRowRecord -> {
                    val tail = record.shape[1] % 256
                    shape(rows, record.shape[1] / 256 * record.code.ringWords(256) + if (tail > 0) record.code.ringWords(tail) else 0)
                }
                else -> refuse("tensors['${record.name}'].parts", "unexpected part '$part'")
            }
            else -> refuse("tensors['${record.name}'].parts", "unknown part '$part'")
        }
    }

    companion object {
        const val MANIFEST = "fitq_manifest.json"

        fun open(folder: Path): FitqCheckpoint {
            val manifest = FitqManifest.parse(folder.resolve(MANIFEST).readBytes())
            val readers = mutableListOf<StreamingSafeTensorsReader>()
            try {
                manifest.shardFiles.mapTo(readers) { StreamingSafeTensorsReader.open(JvmRandomAccessSource.open(folder.resolve(it).toString())) }
            } catch (t: Throwable) {
                readers.forEach(StreamingSafeTensorsReader::close)
                throw t
            }
            val index = readers.flatMapIndexed { shard, reader -> reader.tensors.map { (shard to it.name) to it } }.toMap()
            return FitqCheckpoint(manifest, readers, index)
        }

        private fun little(bytes: ByteArray): ByteBuffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

        private fun ints(bytes: ByteArray): IntArray = little(bytes).asIntBuffer().let { b -> IntArray(b.remaining(), b::get) }
    }
}
