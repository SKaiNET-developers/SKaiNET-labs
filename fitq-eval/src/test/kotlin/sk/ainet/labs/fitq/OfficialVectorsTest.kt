package sk.ainet.labs.fitq

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.float
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64
import kotlin.io.path.readText
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

/** The first row of the E0 table: "Is decoding correct?" */
class OfficialVectorsTest {

    private val expected = Json.parseToJsonElement(Vectors.root.resolve("EXPECTED.json").readText()).jsonObject["files"]!!.jsonObject

    @Test
    fun `single shard checkpoint decodes to the published values`() = checkFolder("single")

    @Test
    fun `sharded checkpoint decodes to the published values`() = checkFolder("sharded")

    private fun checkFolder(folder: String) {
        val golden = expected.getValue(folder).jsonObject
        FitqCheckpoint.open(Vectors.root.resolve(folder)).use { checkpoint ->
            assertEquals(golden.text("weights_sha256"), checkpoint.manifest.weightsSha256)
            val tensors = golden.getValue("tensors").jsonObject
            assertEquals(tensors.keys, checkpoint.manifest.tensors.keys)
            for ((name, want) in tensors) checkTensor(checkpoint, name, want.jsonObject)

            val kinds = checkpoint.manifest.tensors.values
            assertEquals(6, kinds.map { it::class }.toSet().size, "all six storage kinds")
            assertEquals(FitqCode.entries.toSet(), kinds.filterIsInstance<PackedRecord>().map { it.code }.toSet())
        }
    }

    private fun checkTensor(checkpoint: FitqCheckpoint, name: String, want: JsonObject) {
        when (checkpoint.manifest.tensors.getValue(name)) {
            is LinearRecord -> {
                val stored = checkpoint.decodeStored(name)
                assertEquals(want.text("rotated_f32_sha256"), sha256(stored.littleEndian()), "$name, stored basis")
                val weight = checkpoint.decode(name)
                if (want.text("orig_f32_sha256") != sha256(weight.littleEndian())) {
                    val golden = ByteBuffer.wrap(Base64.getDecoder().decode(want.text("orig_f32_b64"))).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                    println("$name: model basis is not bit-identical, checking FITQ's row tolerance")
                    assertRowsClose(FloatArray(golden.remaining(), golden::get), weight, checkpoint.manifest.tensors.getValue(name).shape[1], name)
                }
            }
            is Int8RowRecord, is PackedRowRecord -> {
                val values = checkpoint.decode(name)
                assertContentEquals(want["first16"]!!.jsonArray.map { it.jsonPrimitive.float }, values.take(16), name)
                assertEquals(want.text("values_f32_sha256"), sha256(values.littleEndian()), name)
            }
            is ExactRecord -> assertEquals(want.text("raw_sha256"), sha256(checkpoint.exactBytes(name)), name)
            is SignsRecord -> {
                val signs = checkpoint.signs(name)
                assertEquals(want.text("neg_sha256"), sha256(ByteArray(signs.size) { if (signs.isNegative(it)) 1 else 0 }), name)
            }
        }
    }

    @Test
    fun `end to end INT8 activation references match for all codes`() {
        val folder = Vectors.root.resolve("e2e_256x512")
        val npz = Npz(folder.resolve("e2e_reference.npz"))
        val meta = Json.parseToJsonElement(folder.resolve("e2e_expected.json").readText()).jsonObject
        val (rows, cols) = 256 to 512
        val x = npz.floats("X")
        val batch = x.size / cols

        FitqCheckpoint.open(folder).use { checkpoint ->
            assertEquals(meta.text("weights_sha256"), checkpoint.manifest.weightsSha256)
            val signIn = checkpoint.signs(meta.text("sign_in"))
            val activations = List(batch) { m ->
                val rotated = ActivationReference.rotate(x.copyOfRange(m * cols, (m + 1) * cols), signIn, 128)
                assertRowsClose(npz.floats("X_rot").copyOfRange(m * cols, (m + 1) * cols), rotated, cols, "X_rot")
                ActivationReference.quantize(rotated, ActivationReference.blockSize(checkpoint.manifest.a8BlockSize, cols))
            }
            assertContentEquals(npz.bytes("X_q"), activations.flatMap { it.values.asList() }.toByteArray(), "INT8 activations")
            assertContentEquals(npz.ints("X_block_sum"), activations.flatMap { it.sums.asList() }.toIntArray(), "block sums")
            assertContentEquals(npz.floats("X_scale"), activations.flatMap { it.scales.asList() }.toFloatArray(), "block scales")

            val codes = meta.getValue("codes").jsonObject
            assertEquals(FitqCode.entries.map { it.wireName }.toSet(), codes.keys)
            for ((wireName, entry) in codes) {
                val name = entry.jsonObject.text("tensor")
                val record = checkpoint.manifest.tensors.getValue(name) as PackedRecord
                val q = checkpoint.codes(name)
                val weight = checkpoint.decode(name)
                val scales = checkpoint.rowScales(name)

                val unsigned = activations.map { ActivationReference.blockDots(q, rows, it, signed = false) }
                assertContentEquals(npz.ints("dot_u8__$wireName"), unsigned.flatMap { it.asList() }.toIntArray(), "$wireName unsigned sums")
                assertEquals(entry.jsonObject.text("dot_u8_sha256"), sha256(unsigned.flatMap { it.asList() }.toIntArray().littleEndian()))
                val signed = activations.map { ActivationReference.blockDots(q, rows, it, signed = true) }
                if (record.code.needsSignedShift) {
                    assertContentEquals(npz.ints("dot_s8__$wireName"), signed.flatMap { it.asList() }.toIntArray(), "$wireName signed sums")
                }

                for (m in 0 until batch) {
                    fun want(array: String) = npz.floats("${array}__$wireName").copyOfRange(m * rows, (m + 1) * rows)
                    val y = ActivationReference.combine(unsigned[m], activations[m], scales, record.unit, record.code.centre)
                    assertRowsClose(want("y_rot_a8"), y, rows, "$wireName y_rot_a8")
                    val shifted = ActivationReference.combine(signed[m], activations[m], scales, record.unit, record.code.centre - 128f)
                    assertRowsClose(want("y_rot_a8"), shifted, rows, "$wireName y_rot_a8 from signed codes")
                    assertRowsClose(want("y_a8"), ActivationReference.unrotateOutput(y, checkpoint.outSigns(name), record.rotOut), rows, "$wireName y_a8")
                    val dense = FloatArray(rows) { r ->
                        (0 until cols).sumOf { k -> x[m * cols + k].toDouble() * weight[r * cols + k] }.toFloat()
                    }
                    assertRowsClose(want("y_fp32"), dense, rows, "$wireName y_fp32")
                }
            }
        }
    }

    private fun JsonObject.text(key: String): String = getValue(key).jsonPrimitive.content
}
