package com.stratumsystem.stratummark

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import org.json.JSONObject
import java.io.File
import java.security.KeyStore
import java.security.SecureRandom
import java.time.Instant
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/**
 * Watermark secrets at rest, protected by the Android Keystore.
 *
 * The KGW sampler needs the raw secret in native memory (one HMAC per generated token;
 * a Keystore round trip per token would cost milliseconds). So each secret is encrypted with a
 * non-exportable AES-256-GCM key that lives in the Keystore (hardware-backed where available),
 * stored in app-private storage, and decrypted only for the duration of a generation or detection.
 */
class KeyVault internal constructor(context: Context) {
    private val dir = File(context.noBackupFilesDir, "stratum_mark_keys").apply { mkdirs() }

    private fun wrappingKey(): SecretKey {
        val ks = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
        (ks.getEntry(ALIAS, null) as? KeyStore.SecretKeyEntry)?.let { return it.secretKey }
        val gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, ANDROID_KEYSTORE)
        gen.init(
            KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .build(),
        )
        return gen.generateKey()
    }

    /** Creates a new random key on the device. */
    fun generate(keyId: String? = null, params: KgwParams = KgwParams()): KeyInfo {
        val secret = ByteArray(32).also { SecureRandom().nextBytes(it) }
        val id = keyId ?: ("smk_" + ByteArray(8).also { SecureRandom().nextBytes(it) }.joinToString("") { "%02x".format(it) })
        val info = KeyInfo(id, WatermarkKey.SCHEME, WatermarkKey.VERSION, params,
            WatermarkKey.fingerprint(secret), Instant.now().toString())
        store(WatermarkKey(info, secret))
        secret.fill(0)
        return info
    }

    /** Imports a key file (e.g. provisioned by the Detection API). */
    fun import(keyJson: String): KeyInfo {
        val k = WatermarkKey.fromJson(keyJson)
        store(k)
        k.secret.fill(0)
        return k.info
    }

    fun list(): List<KeyInfo> = dir.listFiles { f -> f.name.endsWith(".json") }.orEmpty()
        .mapNotNull { runCatching { infoFrom(JSONObject(it.readText())) }.getOrNull() }
        .sortedBy { it.created }

    fun get(keyId: String): KeyInfo? = list().firstOrNull { it.keyId == keyId }

    fun delete(keyId: String): Boolean = file(keyId).delete()

    /** Runs [block] with the decrypted secret and wipes it afterwards. */
    internal fun <T> withSecret(keyId: String, block: (KeyInfo, ByteArray) -> T): T {
        val o = JSONObject(file(keyId).takeIf { it.exists() }?.readText() ?: throw NoSuchElementException("unknown key $keyId"))
        val iv = WatermarkKey.hexToBytes(o.getString("iv"))
        val ct = WatermarkKey.hexToBytes(o.getString("ciphertext"))
        val c = Cipher.getInstance(TRANSFORM)
        c.init(Cipher.DECRYPT_MODE, wrappingKey(), GCMParameterSpec(128, iv))
        c.updateAAD(keyId.toByteArray())
        val secret = c.doFinal(ct)
        try {
            return block(infoFrom(o), secret)
        } finally {
            secret.fill(0)
        }
    }

    private fun store(k: WatermarkKey) {
        require(k.info.keyId.matches(Regex("[A-Za-z0-9_.-]{1,64}"))) { "invalid key id" }
        val c = Cipher.getInstance(TRANSFORM)
        c.init(Cipher.ENCRYPT_MODE, wrappingKey())
        c.updateAAD(k.info.keyId.toByteArray())   // binds the ciphertext to its key id
        val ct = c.doFinal(k.secret)
        val o = JSONObject()
            .put("key_id", k.info.keyId).put("scheme", k.info.scheme).put("version", k.info.version)
            .put("params", JSONObject().put("gamma", k.info.params.gamma).put("delta", k.info.params.delta).put("h", k.info.params.h))
            .put("fingerprint", k.info.fingerprint).put("created", k.info.created)
            .put("iv", c.iv.joinToString("") { "%02x".format(it) })
            .put("ciphertext", ct.joinToString("") { "%02x".format(it) })
        file(k.info.keyId).writeText(o.toString())
    }

    private fun infoFrom(o: JSONObject): KeyInfo {
        val p = o.getJSONObject("params")
        return KeyInfo(o.getString("key_id"), o.getString("scheme"), o.getInt("version"),
            KgwParams(p.getDouble("gamma"), p.getDouble("delta"), p.getInt("h")),
            o.getString("fingerprint"), o.optString("created"))
    }

    private fun file(keyId: String) = File(dir, "$keyId.json")

    private companion object {
        const val ANDROID_KEYSTORE = "AndroidKeyStore"
        const val ALIAS = "stratum_mark_wrap_v1"
        const val TRANSFORM = "AES/GCM/NoPadding"
    }
}
