package com.stratumsystem.stratummark

import org.json.JSONObject
import java.security.MessageDigest

/** KGW parameters, identical to core/ and detector-py. */
data class KgwParams(val gamma: Double = 0.25, val delta: Double = 2.0, val h: Int = 1) {
    init {
        require(gamma > 0.0 && gamma < 1.0) { "gamma must be in (0,1)" }
        require(delta >= 0.0 && delta.isFinite()) { "delta must be >= 0" }
        require(h in 1..16) { "h must be in 1..16" }
    }
}

/** Public description of a stored key; never contains the secret. */
data class KeyInfo(
    val keyId: String,
    val scheme: String,
    val version: Int,
    val params: KgwParams,
    val fingerprint: String,
    val created: String,
)

/**
 * Key file as written by `stratum-mark keygen` or returned by `POST /v1/keys`:
 * {"scheme":"kgw","version":1,"key_id":..,"secret":"<hex>","params":{"gamma","delta","h"}}
 */
class WatermarkKey internal constructor(val info: KeyInfo, internal val secret: ByteArray) {
    companion object {
        const val SCHEME = "kgw"
        const val VERSION = 1

        fun fromJson(json: String): WatermarkKey {
            val o = JSONObject(json)
            require(o.optString("scheme") == SCHEME && o.optInt("version") == VERSION) {
                "unsupported scheme/version ${o.optString("scheme")}/${o.optInt("version")}"
            }
            val secret = hexToBytes(o.getString("secret"))
            require(secret.size >= 16) { "secret must be at least 16 bytes" }
            val p = o.optJSONObject("params") ?: JSONObject()
            val params = KgwParams(p.optDouble("gamma", 0.25), p.optDouble("delta", 2.0), p.optInt("h", 1))
            return WatermarkKey(
                KeyInfo(o.getString("key_id"), SCHEME, VERSION, params, fingerprint(secret), o.optString("created", "")),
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
