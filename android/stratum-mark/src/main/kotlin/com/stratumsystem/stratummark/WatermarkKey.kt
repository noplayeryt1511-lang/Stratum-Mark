package com.stratumsystem.stratummark

import org.json.JSONObject
import java.security.MessageDigest

/** Scheme parameters, identical to core/ and detector-py. */
sealed interface MarkParams {
    val scheme: String
    val h: Int
    fun toJson(): JSONObject

    companion object {
        fun fromJson(scheme: String, p: JSONObject): MarkParams = when (scheme) {
            GumbelParams.SCHEME -> GumbelParams(p.optDouble("alpha", 0.1), p.optInt("h", 3))
            KgwParams.SCHEME -> KgwParams(p.optDouble("gamma", 0.25), p.optDouble("delta", 2.0), p.optInt("h", 1))
            else -> throw IllegalArgumentException("unsupported scheme $scheme")
        }
    }
}

/** Distortion-free Gumbel-max watermark with two keys (default). */
data class GumbelParams(val alpha: Double = 0.1, override val h: Int = 3) : MarkParams {
    init {
        require(alpha in 0.0..0.5) { "alpha must be in [0, 0.5]" }
        require(h in 1..16) { "h must be in 1..16" }
    }
    override val scheme get() = SCHEME
    override fun toJson(): JSONObject = JSONObject().put("alpha", alpha).put("h", h)
    companion object { const val SCHEME = "gumbel" }
}

/** KGW green-list watermark; also marks greedy decoding, changes the text distribution. */
data class KgwParams(val gamma: Double = 0.25, val delta: Double = 2.0, override val h: Int = 1) : MarkParams {
    init {
        require(gamma > 0.0 && gamma < 1.0) { "gamma must be in (0,1)" }
        require(delta >= 0.0 && delta.isFinite()) { "delta must be >= 0" }
        require(h in 1..16) { "h must be in 1..16" }
    }
    override val scheme get() = SCHEME
    override fun toJson(): JSONObject = JSONObject().put("gamma", gamma).put("delta", delta).put("h", h)
    companion object { const val SCHEME = "kgw" }
}

/** Arguments of the JNI key/score calls: scheme code, gamma, delta, alpha, h. */
internal fun MarkParams.nativeCode(): Int = if (this is GumbelParams) 1 else 0
internal fun MarkParams.gammaOr() = (this as? KgwParams)?.gamma ?: 0.25
internal fun MarkParams.deltaOr() = (this as? KgwParams)?.delta ?: 2.0
internal fun MarkParams.alphaOr() = (this as? GumbelParams)?.alpha ?: 0.1

/** Public description of a stored key; never contains the secret. */
data class KeyInfo(
    val keyId: String,
    val scheme: String,
    val version: Int,
    val params: MarkParams,
    val fingerprint: String,
    val created: String,
)

/**
 * Key file as written by `stratum-mark keygen` or returned by `POST /v1/keys`:
 * {"scheme":"gumbel"|"kgw","version":1,"key_id":..,"secret":"<hex>","params":{...}}
 */
class WatermarkKey internal constructor(val info: KeyInfo, internal val secret: ByteArray) {
    companion object {
        const val VERSION = 1

        fun fromJson(json: String): WatermarkKey {
            val o = JSONObject(json)
            val scheme = o.optString("scheme")
            require(scheme in setOf(GumbelParams.SCHEME, KgwParams.SCHEME) && o.optInt("version") == VERSION) {
                "unsupported scheme/version $scheme/${o.optInt("version")}"
            }
            val secret = hexToBytes(o.getString("secret"))
            require(secret.size >= 16) { "secret must be at least 16 bytes" }
            val params = MarkParams.fromJson(scheme, o.optJSONObject("params") ?: JSONObject())
            return WatermarkKey(
                KeyInfo(o.getString("key_id"), scheme, VERSION, params, fingerprint(secret), o.optString("created", "")),
                secret,
            )
        }

        /** Same derivation as detector-py WatermarkKey.fingerprint. */
        fun fingerprint(secret: ByteArray): String {
            val md = MessageDigest.getInstance("SHA-256")
            md.update("stratum-mark/fingerprint/".toByteArray())
            md.update(secret)
            return md.digest().joinToString("") { "%02x".format(it) }.substring(0, 16)
        }

        internal fun hexToBytes(s: String): ByteArray {
            require(s.length % 2 == 0) { "odd hex length" }
            return ByteArray(s.length / 2) { i -> s.substring(2 * i, 2 * i + 2).toInt(16).toByte() }
        }
    }
}
