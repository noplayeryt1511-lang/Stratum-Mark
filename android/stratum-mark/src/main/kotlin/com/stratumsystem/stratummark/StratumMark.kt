package com.stratumsystem.stratummark

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.Closeable

data class GenerationOptions(
    val maxTokens: Int = 256,
    val temperature: Float = 0.7f,
    val topK: Int = 40,
    val topP: Float = 0.95f,
    val seed: Int = 1234,
    val applyChatTemplate: Boolean = true,
)

data class GenerationResult(
    val text: String,
    val keyId: String?,
    val promptTokens: Int,
    val generatedTokens: Int,
    val tokensPerSecond: Double,
    val samplingMsPerToken: Double,
)

/**
 * On-device text generation with a KGW watermark (EU AI Act Art. 50(2) marking) and detection.
 *
 * ```
 * val sm = StratumMark(context)
 * val key = sm.keys.generate()                          // or sm.keys.import(json)
 * sm.loadModel("/data/.../qwen2.5-1.5b-instruct-q4_k_m.gguf")
 * val out = sm.generate("Explain photosynthesis.", key.keyId)
 * val res = sm.detect(out.text)                         // tries all stored keys
 * ```
 * All calls are serialized; native work runs on Dispatchers.IO.
 */
class StratumMark(context: Context) : Closeable {
    val keys = KeyVault(context.applicationContext)
    private val lock = Mutex()
    private var handle = 0L

    init {
        NativeBridge.nativeInit(context.applicationInfo.nativeLibraryDir)
    }

    val deviceInfo: JSONObject get() = JSONObject(NativeBridge.nativeDeviceInfo())

    suspend fun loadModel(path: String, threads: Int = 0, contextSize: Int = 4096) = lock.withLock {
        withContext(Dispatchers.IO) {
            if (handle != 0L) NativeBridge.nativeFree(handle)
            handle = NativeBridge.nativeCreate(path, threads, contextSize)
            check(handle != 0L) { "failed to load model $path" }
        }
    }

    val isLoaded: Boolean get() = handle != 0L

    /** Streams generated text. With keyId == null the output is NOT watermarked. */
    fun generateStream(prompt: String, keyId: String?, options: GenerationOptions = GenerationOptions()): Flow<String> = flow {
        lock.withLock {
            val h = requireLoaded()
            prepare(h, prompt, keyId, options)
            try {
                while (true) {
                    val bytes = NativeBridge.nativeNext(h) ?: break
                    if (bytes.isNotEmpty()) emit(String(bytes, Charsets.UTF_8))
                }
            } finally {
                NativeBridge.nativeClearKey(h)   // secret leaves native memory after each generation
            }
        }
    }.flowOn(Dispatchers.IO)

    suspend fun generate(prompt: String, keyId: String?, options: GenerationOptions = GenerationOptions()): GenerationResult =
        lock.withLock {
            withContext(Dispatchers.IO) {
                val h = requireLoaded()
                val nPrompt = prepare(h, prompt, keyId, options)
                val sb = StringBuilder()
                try {
                    while (true) {
                        val bytes = NativeBridge.nativeNext(h) ?: break
                        sb.append(String(bytes, Charsets.UTF_8))
                    }
                } finally {
                    NativeBridge.nativeClearKey(h)
                }
                val st = JSONObject(NativeBridge.nativeStats(h))
                val n = st.getInt("n_gen")
                GenerationResult(
                    text = sb.toString(),
                    keyId = keyId,
                    promptTokens = nPrompt,
                    generatedTokens = n,
                    tokensPerSecond = if (n > 0) 1000.0 * n / st.getDouble("gen_ms") else 0.0,
                    samplingMsPerToken = if (n > 0) st.getDouble("sample_ms") / n else 0.0,
                )
            }
        }

    /** Raw stats of the last generation (JSON, for benchmarks). */
    fun lastStats(): JSONObject = JSONObject(NativeBridge.nativeStats(requireLoaded()))

    /**
     * Detects the watermark with the loaded model's tokenizer. keyId == null tries every stored key
     * and returns the strongest result (the reported FPR then accounts for the number of keys).
     */
    suspend fun detect(text: String, keyId: String? = null, zThreshold: Double = DetectionResult.DEFAULT_Z_THRESHOLD): DetectionResult =
        lock.withLock {
            withContext(Dispatchers.IO) {
                val h = requireLoaded()
                val tokens = NativeBridge.nativeTokenize(h, text.toByteArray(Charsets.UTF_8))
                val ids = keyId?.let { listOf(it) } ?: keys.list().map { it.keyId }
                require(ids.isNotEmpty()) { "no watermark keys stored" }
                // Bonferroni: testing k keys at threshold z multiplies the false-positive rate by k
                ids.map { id -> score(id, tokens, zThreshold, ids.size) }.maxBy { it.zScore }
            }
        }

    private fun score(keyId: String, tokens: IntArray, zThreshold: Double, nKeys: Int): DetectionResult =
        keys.withSecret(keyId) { info, secret ->
            val q = info.params
            val r = NativeBridge.nativeScore(secret, q.nativeCode(), q.gammaOr(), q.deltaOr(), q.alphaOr(), q.h, tokens)
            val nScored = r[1].toInt()
            DetectionResult(
                keyId = info.keyId, scheme = info.scheme, version = info.version,
                nTokens = r[0].toInt(), nScored = nScored, nGreen = r[2].toInt(), zScore = r[3], pValue = r[4],
                zThreshold = zThreshold,
                falsePositiveRate = minOf(1.0, nKeys * DetectionResult.pFromZ(zThreshold)),
                verdict = DetectionResult.verdictOf(nScored, r[3], zThreshold),
            )
        }

    private fun prepare(h: Long, prompt: String, keyId: String?, o: GenerationOptions): Int {
        if (keyId != null) {
            keys.withSecret(keyId) { info, secret ->
                val q = info.params
                check(NativeBridge.nativeSetKey(h, secret, q.nativeCode(), q.gammaOr(), q.deltaOr(), q.alphaOr(), q.h) == 0) {
                    "invalid key $keyId"
                }
            }
        } else {
            NativeBridge.nativeClearKey(h)
        }
        val n = NativeBridge.nativeStart(h, prompt.toByteArray(Charsets.UTF_8), o.maxTokens, o.temperature, o.topK,
            o.topP, o.seed, o.applyChatTemplate)
        check(n >= 0) { "prompt failed ($n)" }
        return n
    }

    private fun requireLoaded(): Long = handle.also { check(it != 0L) { "no model loaded" } }

    override fun close() {
        if (handle != 0L) {
            NativeBridge.nativeFree(handle)
            handle = 0L
        }
    }
}
