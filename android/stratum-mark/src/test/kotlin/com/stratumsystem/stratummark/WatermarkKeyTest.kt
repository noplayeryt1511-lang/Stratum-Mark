package com.stratumsystem.stratummark

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class WatermarkKeyTest {
    // bench/keys/bench_key.json (public benchmark key)
    private val json = """{"scheme":"kgw","version":1,"key_id":"bench-public-v1",
        "secret":"SECRET","params":{"gamma":0.25,"delta":2.0,"h":1}}"""

    @Test fun parsesKeyFile() {
        val k = WatermarkKey.fromJson(json.replace("SECRET", "00".repeat(32)))
        assertEquals("bench-public-v1", k.info.keyId)
        assertEquals(KgwParams(0.25, 2.0, 1), k.info.params)
        assertEquals(32, k.secret.size)
    }

    @Test fun parsesGumbelKeyFile() {
        val g = json.replace("\"kgw\"", "\"gumbel\"").replace("SECRET", "00".repeat(32))
            .replace("{\"gamma\":0.25,\"delta\":2.0,\"h\":1}", "{\"alpha\":0.1,\"h\":3}")
        val k = WatermarkKey.fromJson(g)
        assertEquals("gumbel", k.info.scheme)
        assertEquals(GumbelParams(0.1, 3), k.info.params)
    }

    @Test fun rejectsOtherSchemes() {
        assertThrows(IllegalArgumentException::class.java) {
            WatermarkKey.fromJson(json.replace("\"kgw\"", "\"unigram\"").replace("SECRET", "00".repeat(32)))
        }
        assertThrows(IllegalArgumentException::class.java) {
            WatermarkKey.fromJson(json.replace("\"kgw\"", "\"gumbel\"").replace("SECRET", "00".repeat(32))
                .replace("{\"gamma\":0.25,\"delta\":2.0,\"h\":1}", "{\"alpha\":0.9}"))
        }
    }

    @Test fun fingerprintMatchesPython() {
        // python: WatermarkKey(..., secret=bytes(32)).fingerprint
        assertEquals(FP_ZERO_32, WatermarkKey.fingerprint(ByteArray(32)))
    }

    @Test fun pValue() {
        assertEquals(3.167e-5, DetectionResult.pFromZ(4.0), 1e-7)
        assertEquals(0.5, DetectionResult.pFromZ(0.0), 1e-7)
    }

    @Test fun verdicts() {
        assertEquals(Verdict.INSUFFICIENT, DetectionResult.verdictOf(49, 10.0, 4.0))
        assertEquals(Verdict.WATERMARKED, DetectionResult.verdictOf(50, 4.0, 4.0))
        assertEquals(Verdict.NOT_WATERMARKED, DetectionResult.verdictOf(200, 1.0, 4.0))
    }

    private companion object {
        const val FP_ZERO_32 = "78f1324ca59aa337"
    }
}
