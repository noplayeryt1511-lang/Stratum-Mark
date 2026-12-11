package com.stratumsystem.stratummark

import kotlin.math.sqrt

enum class Verdict { WATERMARKED, NOT_WATERMARKED, INSUFFICIENT }

data class DetectionResult(
    val keyId: String,
    val scheme: String,
    val version: Int,
    val nTokens: Int,
    val nScored: Int,
    val nGreen: Int,
    val zScore: Double,
    val pValue: Double,
    val zThreshold: Double,
    val falsePositiveRate: Double,
    val verdict: Verdict,
) {
    val message: String
        get() = when (verdict) {
            Verdict.WATERMARKED -> "Watermark detected (key $keyId)."
            Verdict.NOT_WATERMARKED -> "No watermark detected for key $keyId."
            Verdict.INSUFFICIENT -> "Not conclusive: only $nScored distinct tokens scored, $MIN_SCORED_TOKENS needed."
        }

    companion object {
        const val MIN_SCORED_TOKENS = 50
        const val DEFAULT_Z_THRESHOLD = 4.0

        /** One-sided normal tail P(Z >= z) (Abramowitz-Stegun 7.1.26 via erfc; |err| < 1.5e-7). */
        fun pFromZ(z: Double): Double {
            val x = z / sqrt(2.0)
            val t = 1.0 / (1.0 + 0.3275911 * kotlin.math.abs(x))
            val y = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
            val erfcAbs = y * kotlin.math.exp(-x * x)
            val erfc = if (x >= 0) erfcAbs else 2.0 - erfcAbs
            return 0.5 * erfc
        }

        internal fun verdictOf(nScored: Int, z: Double, threshold: Double): Verdict = when {
            nScored < MIN_SCORED_TOKENS -> Verdict.INSUFFICIENT
            z >= threshold -> Verdict.WATERMARKED
            else -> Verdict.NOT_WATERMARKED
        }
    }
}
