package sk.ainet.labs.fitq

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Path
import kotlin.io.path.readBytes
import kotlin.io.path.readText
import kotlin.io.path.writeBytes
import kotlin.io.path.writeText
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

class FitqManifestTest {

    private val text = Vectors.root.resolve("single/${FitqCheckpoint.MANIFEST}").readText()
    private val packed = "model.language_model.layers.0.proj_fq4.weight"

    @TempDir
    lateinit var temp: Path

    @Test
    fun `weights digest matches the normative vector of the specification`() {
        // FORMAT.md §1.2, "Normative v2 weights_sha256 Test Vector", with the parts and shard it ignores.
        val sha = Json.parseToJsonElement("""{"L0.in.q":"${"11".repeat(32)}","model.layers.0.self_attn.q_proj.weight":"${"22".repeat(32)}"}""")
        val records = Json.parseToJsonElement(
            """{"model.layers.0.self_attn.q_proj.weight":{"kind":"packed","layer":0,"role":"attn","shape":[16,16],"code":"fq0p5",
               "effort":"1x","rot_in":16,"rot_out":1,"sign_in":"L0.in.q","tile_order":"input_major","unit":0.7529288530349731,
               "parts":{"streams":"a"},"shard":1},
               "L0.in.q":{"kind":"signs","layer":0,"role":"signs","shape":[16],"n":16,"block":16,"parts":{"bits":"b"},"shard":0}}""",
        )
        assertEquals(
            "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57",
            FitqManifest.weightsSha256(sha.jsonObject, records.jsonObject),
        )
    }

    @Test
    fun `an edited and signed manifest is accepted`() {
        // Without this, the refusals below could pass because the test signs manifests wrongly.
        val manifest = FitqManifest.parse(edit(meta = { it + ("snapshot" to JsonPrimitive("2.0")) + ("a8_block_size" to JsonNull) }))
        assertEquals("2.0", manifest.snapshot)
        assertNull(manifest.a8BlockSize)
        assertEquals(128, FitqManifest.parse(edit(meta = { it - "a8_block_size" })).a8BlockSize)
    }

    @Test
    fun `what this reader does not support is refused by name`() {
        fun refused(field: String, bytes: ByteArray) =
            assertEquals(field, assertFailsWith<FitqFormatException>(field) { FitqManifest.parse(bytes) }.field)

        refused("version", edit(root = { it + ("version" to JsonPrimitive(1)) }))
        refused("meta.snapshot", edit(meta = { it + ("snapshot" to JsonPrimitive("1.0")) }))
        refused("meta.required_features", edit(meta = { it + ("required_features" to JsonArray(listOf(JsonPrimitive("new")))) }))
        refused("meta.partial", edit(meta = { it + ("partial" to Json.parseToJsonElement("""{"layers":[0]}""")) }))
        refused("meta.trim", edit(meta = { it + ("trim" to Json.parseToJsonElement("""{"layers":1,"of":2}""")) }))
        refused("meta.a8_block_size", edit(meta = { it + ("a8_block_size" to JsonPrimitive(100)) }))
        refused("tensors['$packed'].code", edit(record = { it + ("code" to JsonPrimitive("t4")) }))
        refused("tensors['$packed'].kind", edit(record = { it + ("kind" to JsonPrimitive("plain6")) }))
        refused("tensors['$packed'].unit", edit(record = { it + ("unit" to JsonPrimitive(0.1)) }))
        refused("tensors['$packed'].sign_in", edit(record = { it + ("sign_in" to JsonPrimitive("missing")) }))
    }

    @Test
    fun `a changed manifest does not match its signature`() {
        val at = text.indexOf("\"rot_in\":16")
        val changed = text.replaceRange(at, at + 11, "\"rot_in\":1 ").encodeToByteArray()
        assertEquals("meta.signature", assertFailsWith<FitqFormatException> { FitqManifest.parse(changed) }.field)
    }

    @Test
    fun `one flipped bit in a weight is found when the weight is read`() {
        val folder = copyOfSingle()
        val shard = folder.resolve("model.safetensors")
        val bytes = shard.readBytes()
        val info = FitqCheckpoint.open(Vectors.root.resolve("single")).use { it.manifest.tensors.getValue(packed).parts.getValue("streams") }
        val header = String(bytes, 8, 10496 - 8, Charsets.UTF_8).trimEnd()
        val offset = Json.parseToJsonElement(header).jsonObject[info]!!.jsonObject["data_offsets"]!!.let { (it as JsonArray)[0].jsonPrimitive.content.toInt() }
        bytes[10496 + offset + 5] = (bytes[10496 + offset + 5].toInt() xor 1).toByte()
        shard.writeBytes(bytes)
        FitqCheckpoint.open(folder).use { checkpoint ->
            assertEquals("meta.tensor_sha256['$packed']", assertFailsWith<FitqFormatException> { checkpoint.decode(packed) }.field)
        }
    }

    @Test
    fun `the stored unit is used and not the default of the code`() {
        val folder = copyOfSingle()
        folder.resolve(FitqCheckpoint.MANIFEST).writeBytes(edit(record = { it + ("unit" to JsonPrimitive(0.25)) }))
        val default = FitqCheckpoint.open(Vectors.root.resolve("single")).use { Triple(it.codes(packed), it.rowScales(packed), it.decodeStored(packed)) }
        val changed = FitqCheckpoint.open(folder).use { it.decodeStored(packed) }
        val (codes, scales, defaultValues) = default
        assertContentEquals(FloatArray(codes.size) { (codes[it] - 28.5f) * 0.25f * scales[it / 16] }, changed)
        check(!defaultValues.contentEquals(changed))
    }

    private fun copyOfSingle(): Path {
        for (file in listOf(FitqCheckpoint.MANIFEST, "model.safetensors")) {
            temp.resolve(file).writeBytes(Vectors.root.resolve("single/$file").readBytes())
        }
        return temp
    }

    /** The manifest with an edit applied, and with its digests made valid again. */
    private fun edit(
        root: (Map<String, JsonElement>) -> Map<String, JsonElement> = { it },
        meta: (Map<String, JsonElement>) -> Map<String, JsonElement> = { it },
        record: (Map<String, JsonElement>) -> Map<String, JsonElement> = { it },
    ): ByteArray {
        val old = Json.parseToJsonElement(text).jsonObject
        val oldRecords = old.getValue("tensors").jsonObject
        val records = JsonObject(oldRecords + (packed to JsonObject(record(oldRecords.getValue(packed).jsonObject))))
        val oldMeta = old.getValue("meta").jsonObject
        val digest = FitqManifest.weightsSha256(oldMeta.getValue("tensor_sha256").jsonObject, records)
        val zeros = "0".repeat(64)
        val newMeta = JsonObject(meta(oldMeta + ("weights_sha256" to JsonPrimitive(digest)) + ("signature" to JsonPrimitive(zeros))))
        val unsigned = JsonObject(root(old + ("tensors" to records) + ("meta" to newMeta))).toString()
        return unsigned.replace("\"signature\":\"$zeros\"", "\"signature\":\"${sha256(unsigned.encodeToByteArray())}\"").encodeToByteArray()
    }
}
