package com.stratumsystem.stratummark

/** JNI surface of libstratummark.so. Internal: use [StratumMark]. */
internal object NativeBridge {
    init {
        System.loadLibrary("stratummark")
    }

    @JvmStatic external fun nativeInit(nativeLibDir: String?)
    @JvmStatic external fun nativeDeviceInfo(): String
    @JvmStatic external fun nativeCreate(modelPath: String, threads: Int, nCtx: Int): Long
    @JvmStatic external fun nativeFree(handle: Long)
    @JvmStatic external fun nativeSetKey(
        handle: Long, secret: ByteArray, scheme: Int, gamma: Double, delta: Double, alpha: Double, h: Int,
    ): Int
    @JvmStatic external fun nativeClearKey(handle: Long)
    @JvmStatic external fun nativeStart(
        handle: Long, prompt: ByteArray, maxTokens: Int, temp: Float, topK: Int, topP: Float, seed: Int, chat: Boolean,
    ): Int
    @JvmStatic external fun nativeNext(handle: Long): ByteArray?
    @JvmStatic external fun nativeStats(handle: Long): String
    @JvmStatic external fun nativeTokenize(handle: Long, text: ByteArray): IntArray
    @JvmStatic external fun nativeScore(
        secret: ByteArray, scheme: Int, gamma: Double, delta: Double, alpha: Double, h: Int, tokens: IntArray,
    ): DoubleArray
}
