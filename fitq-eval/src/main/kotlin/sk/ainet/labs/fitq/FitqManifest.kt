package sk.ainet.labs.fitq

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.int
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.security.MessageDigest

/** A checkpoint this reader does not accept. [field] names the part of the manifest that is at fault. */
class FitqFormatException(val field: String, why: String) : Exception("$field: $why")

internal fun refuse(field: String, why: String): Nothing = throw FitqFormatException(field, why)

internal fun sha256(vararg parts: ByteArray): String {
    val digest = MessageDigest.getInstance("SHA-256")
    parts.forEach(digest::update)
    return digest.digest().joinToString("") { "%02x".format(it) }
}

/** One entry of `tensors`. [parts] maps the logical part name to its name in the safetensors shard. */
sealed interface FitqRecord {
    val name: String
    val shape: List<Int>
    val shard: Int
    val parts: Map<String, String>
}

/** A linear weight `[rows, cols]` that may be stored in a rotated basis. */
sealed interface LinearRecord : FitqRecord {
    val rotIn: Int
    val rotOut: Int
    val signIn: String?
}

data class PackedRecord(
    override val name: String, override val shape: List<Int>, override val shard: Int, override val parts: Map<String, String>,
    override val rotIn: Int, override val rotOut: Int, override val signIn: String?, val code: FitqCode, val unit: Float,
) : LinearRecord

data class Plain8Record(
    override val name: String, override val shape: List<Int>, override val shard: Int, override val parts: Map<String, String>,
    override val rotIn: Int, override val rotOut: Int, override val signIn: String?,
) : LinearRecord

data class Int8RowRecord(
    override val name: String, override val shape: List<Int>, override val shard: Int, override val parts: Map<String, String>,
) : FitqRecord

data class PackedRowRecord(
    override val name: String, override val shape: List<Int>, override val shard: Int, override val parts: Map<String, String>,
    val code: FitqCode, val unit: Float,
) : FitqRecord

data class ExactRecord(
    override val name: String, override val shape: List<Int>, override val shard: Int, override val parts: Map<String, String>,
    val dtype: String,
) : FitqRecord

data class SignsRecord(
    override val name: String, override val shape: List<Int>, override val shard: Int, override val parts: Map<String, String>,
    val block: Int,
) : FitqRecord

/**
 * A verified `fitq_manifest.json` (FORMAT.md §1).
 *
 * @property a8BlockSize activation block size, or `null` for one block per token
 */
class FitqManifest private constructor(
    val snapshot: String,
    val a8BlockSize: Int?,
    val shardFiles: List<String>,
    val tensorSha256: Map<String, String>,
    val weightsSha256: String,
    val tensors: Map<String, FitqRecord>,
) {
    companion object {
        private val HEX64 = Regex("[0-9a-f]{64}")
        private val PLAIN_FILE = Regex("[A-Za-z0-9_-][A-Za-z0-9_.-]*\\.safetensors")
        private val FITQ1_CODES = setOf("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6")

        /** Parse and check [bytes]; throws [FitqFormatException] before any weight is read. */
        fun parse(bytes: ByteArray): FitqManifest {
            val root = Json.parseToJsonElement(bytes.decodeToString()).jsonObject
            if (root.text("format") != "FITQ") refuse("format", "not FITQ")
            if (root["version"]?.jsonPrimitive?.intOrNull != 2) refuse("version", "${root["version"]} is not 2")
            if (root.text("tile_order") != "input_major") refuse("tile_order", "${root["tile_order"]} is not input_major")
            val meta = root["meta"] as? JsonObject ?: refuse("meta", "missing")

            val snapshot = meta.text("snapshot")
            if (snapshot != "2.0" && snapshot != "2.0-dev") refuse("meta.snapshot", "$snapshot is not 2.0 or 2.0-dev")
            meta["required_features"]?.let { refuse("meta.required_features", "$it is not implemented") }
            if ("partial" !in meta) refuse("meta.partial", "missing")
            if (meta["partial"] != JsonNull) refuse("meta.partial", "a layer-set checkpoint is not a complete model")
            if ((meta["trim"] ?: JsonNull) != JsonNull) refuse("meta.trim", "a trimmed checkpoint is not a complete model")

            val signature = hex(meta, "signature")
            if (signature != signatureOf(bytes, signature)) refuse("meta.signature", "does not match the manifest")
            val records = root["tensors"] as? JsonObject ?: refuse("tensors", "missing")
            val tensorSha = meta["tensor_sha256"] as? JsonObject ?: refuse("meta.tensor_sha256", "missing")
            if (tensorSha.keys != records.keys) refuse("meta.tensor_sha256", "does not list exactly the tensors")
            val weightsSha = hex(meta, "weights_sha256")
            if (weightsSha != weightsSha256(tensorSha, records)) refuse("meta.weights_sha256", "does not match the records")

            val shards = (meta["shards"] as? JsonArray ?: refuse("meta.shards", "missing")).map {
                val file = it.jsonObject.text("file").orEmpty()
                if (!PLAIN_FILE.matches(file)) refuse("meta.shards", "'$file' is not a plain safetensors file name")
                file
            }
            val tensors = records.mapValues { (name, r) -> record(name, r.jsonObject, shards.size) }
            for (t in tensors.values) if (t is LinearRecord) checkSigns(t, tensors)
            return FitqManifest(
                snapshot, a8BlockSize(meta), shards, tensorSha.mapValues { it.value.jsonPrimitive.content }, weightsSha, tensors,
            )
        }

        /**
         * The layout-invariant digest of §1.2 rule 11: the records without their physical placement,
         * with `unit` as the hex of its FP32 bits, so that no float is ever formatted.
         */
        fun weightsSha256(tensorSha256: JsonObject, records: JsonObject): String {
            val logical = records.mapValues { (_, r) ->
                JsonObject((r.jsonObject - "parts" - "shard").mapValues { (key, v) ->
                    if (key == "unit") JsonPrimitive("%08x".format(v.jsonPrimitive.content.toFloat().toRawBits())) else v
                })
            }
            val root = JsonObject(mapOf("tensor_sha256" to tensorSha256, "tensors" to JsonObject(logical)))
            return sha256(canonical(root).encodeToByteArray())
        }

        private fun signatureOf(bytes: ByteArray, signature: String): String {
            // The manifest is canonical ASCII JSON, so characters and bytes are the same thing here.
            val text = bytes.toString(Charsets.ISO_8859_1)
            val field = "\"signature\":\""
            val at = text.indexOf(field + signature)
            if (at < 0) refuse("meta.signature", "not stored in canonical form")
            val start = at + field.length
            return sha256(text.replaceRange(start, start + 64, "0".repeat(64)).toByteArray(Charsets.ISO_8859_1))
        }

        private fun canonical(e: JsonElement): String = when (e) {
            is JsonObject -> e.entries.sortedWith { a, b -> compareCodePoints(a.key, b.key) }
                .joinToString(",", "{", "}") { (k, v) -> quote(k) + ":" + canonical(v) }
            is JsonArray -> e.joinToString(",", "[", "]", transform = ::canonical)
            is JsonPrimitive -> if (e.isString) quote(e.content) else e.content
        }

        private fun compareCodePoints(a: String, b: String): Int =
            java.util.Arrays.compare(a.codePoints().toArray(), b.codePoints().toArray())

        private fun quote(s: String): String = buildString {
            append('"')
            for (c in s) when {
                c == '"' || c == '\\' -> append('\\').append(c)
                c == '\b' -> append("\\b")
                c == '\t' -> append("\\t")
                c == '\n' -> append("\\n")
                c == '\u000C' -> append("\\f")
                c == '\r' -> append("\\r")
                // Python's ensure_ascii writes DEL (0x7F) as it is.
                c.code in 0x20..0x7F -> append(c)
                else -> append("\\u%04x".format(c.code))
            }
            append('"')
        }

        private fun a8BlockSize(meta: JsonObject): Int? {
            val stored = meta["a8_block_size"] ?: return 128
            if (stored == JsonNull) return null
            val size = stored.jsonPrimitive.intOrNull
            if (size == null || size < 16 || !isPowerOfTwo(size)) refuse("meta.a8_block_size", "$stored is not null or a power of two >= 16")
            return size
        }

        private fun record(name: String, r: JsonObject, shardCount: Int): FitqRecord {
            val at = "tensors['$name']"
            val shape = (r["shape"] as? JsonArray ?: refuse("$at.shape", "missing")).map { it.jsonPrimitive.int }
            val shard = r["shard"]?.jsonPrimitive?.intOrNull ?: refuse("$at.shard", "missing")
            if (shard !in 0 until shardCount) refuse("$at.shard", "$shard is not a shard index")
            val parts = (r["parts"] as? JsonObject ?: refuse("$at.parts", "missing")).mapValues { it.value.jsonPrimitive.content }

            fun code(): FitqCode {
                val code = r.text("code").orEmpty()
                if (code in FITQ1_CODES) refuse("$at.code", "FITQ 1.0 code $code is illegal in version 2")
                return FitqCode.of(code) ?: refuse("$at.code", "unknown code '$code'")
            }
            fun unit(): Float {
                val stored = r["unit"]?.jsonPrimitive?.content?.toDoubleOrNull() ?: refuse("$at.unit", "missing")
                val unit = stored.toFloat()
                if (unit.toDouble() != stored || !unit.isFinite() || unit <= 0f) refuse("$at.unit", "$stored is not a positive FP32 value")
                return unit
            }
            fun rotation(key: String, dim: Int): Int {
                val b = r[key]?.jsonPrimitive?.intOrNull ?: refuse("$at.$key", "missing")
                if (b < 1 || !isPowerOfTwo(b) || dim % b != 0) refuse("$at.$key", "$b is not a power of two dividing $dim")
                return b
            }
            fun requireMatrix(multiple: Int) {
                if (shape.size != 2 || shape.any { it < 1 || it % multiple != 0 }) refuse("$at.shape", "$shape is not a matrix in multiples of $multiple")
            }

            return when (val kind = r.text("kind")) {
                "packed", "plain8" -> {
                    requireMatrix(16)
                    val rotIn = rotation("rot_in", shape[1])
                    val rotOut = rotation("rot_out", shape[0])
                    val signIn = r["sign_in"]?.takeIf { it != JsonNull }?.jsonPrimitive?.content
                    if ((signIn != null) != (rotIn > 1)) refuse("$at.sign_in", "$signIn with rot_in = $rotIn")
                    if (kind == "plain8") Plain8Record(name, shape, shard, parts, rotIn, rotOut, signIn)
                    else {
                        if (r.text("tile_order") != "input_major") refuse("$at.tile_order", "is not input_major")
                        PackedRecord(name, shape, shard, parts, rotIn, rotOut, signIn, code(), unit())
                    }
                }
                "int8row" -> { requireMatrix(1); Int8RowRecord(name, shape, shard, parts) }
                "packedrow" -> {
                    requireMatrix(1)
                    val code = code()
                    val tail = shape[1] % 256
                    if (tail != 0 && !RingDecoder.isValidRing(code, tail)) refuse("$at.shape", "${code.wireName} cannot store rows of ${shape[1]}")
                    PackedRowRecord(name, shape, shard, parts, code, unit())
                }
                "exact" -> ExactRecord(name, shape, shard, parts, r.text("dtype") ?: refuse("$at.dtype", "missing"))
                "signs" -> {
                    val n = r["n"]?.jsonPrimitive?.intOrNull
                    if (n == null || n < 1 || shape != listOf(n)) refuse("$at.n", "$n does not match shape $shape")
                    SignsRecord(name, shape, shard, parts, rotation("block", n))
                }
                else -> refuse("$at.kind", "unknown kind '$kind'")
            }
        }

        private fun checkSigns(t: LinearRecord, tensors: Map<String, FitqRecord>) {
            val name = t.signIn ?: return
            val signs = tensors[name] as? SignsRecord ?: refuse("tensors['${t.name}'].sign_in", "'$name' is not a signs record")
            if (signs.shape[0] != t.shape[1] || signs.block != t.rotIn) {
                refuse("tensors['${t.name}'].sign_in", "'$name' has ${signs.shape[0]} signs in blocks of ${signs.block}")
            }
        }

        private fun hex(meta: JsonObject, key: String): String =
            meta.text(key)?.takeIf(HEX64::matches) ?: refuse("meta.$key", "missing or not 64 hex digits")

        private fun JsonObject.text(key: String): String? = (this[key] as? JsonPrimitive)?.takeIf { it.isString }?.content

        private fun isPowerOfTwo(n: Int) = n and (n - 1) == 0
    }
}
