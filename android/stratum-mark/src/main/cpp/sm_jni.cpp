// JNI bridge for com.stratumsystem.stratummark.NativeBridge.
// Text crosses the boundary as UTF-8 byte arrays: NewStringUTF expects *modified* UTF-8 and
// aborts on 4-byte sequences (emoji), so decoding happens on the Kotlin side.
#include "sm_engine.h"

#include <jni.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <algorithm>
#include <vector>

#define JFN(name) Java_com_stratumsystem_stratummark_NativeBridge_##name

static sm_engine *E(jlong h) { return reinterpret_cast<sm_engine *>(h); }

static std::string jstr(JNIEnv *env, jbyteArray a) {
    if (!a) return {};
    const jsize n = env->GetArrayLength(a);
    std::string s((size_t) n, '\0');
    env->GetByteArrayRegion(a, 0, n, reinterpret_cast<jbyte *>(s.data()));
    return s;
}

static jbyteArray jbytes(JNIEnv *env, const char *p, size_t n) {
    jbyteArray a = env->NewByteArray((jsize) n);
    env->SetByteArrayRegion(a, 0, (jsize) n, reinterpret_cast<const jbyte *>(p));
    return a;
}

static jstring jascii(JNIEnv *env, const std::string &s) {  // JSON with ASCII content only
    return env->NewStringUTF(s.c_str());
}

extern "C" {

JNIEXPORT void JNICALL JFN(nativeInit)(JNIEnv *env, jclass, jstring libDir) {
    const char *dir = libDir ? env->GetStringUTFChars(libDir, nullptr) : nullptr;
    sm_engine_global_init(dir);
    if (dir) env->ReleaseStringUTFChars(libDir, dir);
}

JNIEXPORT jstring JNICALL JFN(nativeDeviceInfo)(JNIEnv *env, jclass) {
    const sm_device_info d = sm_detect_device();
    char buf[512];
    std::snprintf(buf, sizeof buf,
        "{\"soc\":\"%s\",\"n_cores\":%d,\"big_cores\":%d,\"mid_cores\":%d,\"little_cores\":%d,"
        "\"big_mhz\":%d,\"sdot\":%s,\"i8mm\":%s,\"fp16\":%s,\"bf16\":%s,\"sme2\":%s,\"default_threads\":%d}",
        d.soc, d.n_cores, d.big_cores, d.mid_cores, d.little_cores, d.big_mhz,
        d.has_sdot ? "true" : "false", d.has_i8mm ? "true" : "false", d.has_fp16 ? "true" : "false",
        d.has_bf16 ? "true" : "false", d.has_sme2 ? "true" : "false", d.default_threads);
    return jascii(env, buf);
}

JNIEXPORT jlong JNICALL JFN(nativeCreate)(JNIEnv *env, jclass, jstring path, jint threads, jint nCtx) {
    const char *p = env->GetStringUTFChars(path, nullptr);
    sm_engine *e = sm_engine_create(p, threads, nCtx);
    env->ReleaseStringUTFChars(path, p);
    return reinterpret_cast<jlong>(e);
}

JNIEXPORT void JNICALL JFN(nativeFree)(JNIEnv *, jclass, jlong h) { sm_engine_free(E(h)); }

// scheme: 0 = kgw (gamma, delta, h), 1 = gumbel (alpha, h)
JNIEXPORT jint JNICALL JFN(nativeSetKey)(JNIEnv *env, jclass, jlong h, jbyteArray secret, jint scheme,
                                         jdouble gamma, jdouble delta, jdouble alpha, jint ctxWidth) {
    const jsize n = env->GetArrayLength(secret);
    std::vector<uint8_t> s((size_t) n);
    env->GetByteArrayRegion(secret, 0, n, reinterpret_cast<jbyte *>(s.data()));
    int rc;
    if (scheme == 1) {
        sm_gumbel_params p{alpha, (uint32_t) ctxWidth};
        rc = sm_engine_set_key_gumbel(E(h), s.data(), s.size(), &p);
    } else {
        sm_kgw_params p{gamma, delta, (uint32_t) ctxWidth};
        rc = sm_engine_set_key(E(h), s.data(), s.size(), &p);
    }
    std::fill(s.begin(), s.end(), 0);
    return rc;
}

JNIEXPORT void JNICALL JFN(nativeClearKey)(JNIEnv *, jclass, jlong h) { sm_engine_clear_key(E(h)); }

JNIEXPORT jint JNICALL JFN(nativeStart)(JNIEnv *env, jclass, jlong h, jbyteArray prompt, jint maxTokens,
                                        jfloat temp, jint topK, jfloat topP, jint seed, jboolean chat) {
    sm_gen_params g = sm_gen_default_params();
    g.max_tokens = maxTokens;
    g.temp = temp;
    g.top_k = topK;
    g.top_p = topP;
    g.seed = (uint32_t) seed;
    g.chat = chat;
    return sm_engine_start(E(h), jstr(env, prompt).c_str(), &g);
}

// returns UTF-8 bytes of the next piece, an empty array for a partial UTF-8 piece, or null when done
JNIEXPORT jbyteArray JNICALL JFN(nativeNext)(JNIEnv *env, jclass, jlong h) {
    char out[640];
    const int rc = sm_engine_next(E(h), out, sizeof out);
    if (rc == 1) return nullptr;
    if (rc < 0) {
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), "decode failed");
        return nullptr;
    }
    return jbytes(env, out, std::strlen(out));
}

JNIEXPORT jstring JNICALL JFN(nativeStats)(JNIEnv *env, jclass, jlong h) {
    sm_gen_stats s;
    sm_engine_stats(E(h), &s);
    char buf[384];
    std::snprintf(buf, sizeof buf,
        "{\"n_prompt\":%d,\"n_gen\":%d,\"prompt_ms\":%.3f,\"gen_ms\":%.3f,\"sample_ms\":%.3f,"
        "\"watermarked\":%s,\"n_biased\":%llu,\"n_evaluated\":%llu,\"model\":\"%s\"}",
        s.n_prompt, s.n_gen, s.prompt_ms, s.gen_ms, s.sample_ms, s.watermarked ? "true" : "false",
        (unsigned long long) s.n_biased, (unsigned long long) s.n_evaluated, sm_engine_model_desc(E(h)));
    return jascii(env, buf);
}

JNIEXPORT jintArray JNICALL JFN(nativeTokenize)(JNIEnv *env, jclass, jlong h, jbyteArray text) {
    const std::string t = jstr(env, text);
    std::vector<int32_t> toks(t.size() + 16);
    int n = sm_engine_tokenize(E(h), t.c_str(), toks.data(), (int) toks.size());
    if (n < 0) {
        toks.resize((size_t) -n);
        n = sm_engine_tokenize(E(h), t.c_str(), toks.data(), (int) toks.size());
    }
    jintArray a = env->NewIntArray(n);
    env->SetIntArrayRegion(a, 0, n, reinterpret_cast<const jint *>(toks.data()));
    return a;
}

// [n_tokens, n_scored, n_green, z, p_value]; gumbel: n_green = tokens with score > 1 (share 1/e unmarked)
JNIEXPORT jdoubleArray JNICALL JFN(nativeScore)(JNIEnv *env, jclass, jbyteArray secret, jint scheme, jdouble gamma,
                                                jdouble delta, jdouble alpha, jint ctxWidth, jintArray tokens) {
    const jsize ns = env->GetArrayLength(secret);
    std::vector<uint8_t> s((size_t) ns);
    env->GetByteArrayRegion(secret, 0, ns, reinterpret_cast<jbyte *>(s.data()));
    const jsize nt = env->GetArrayLength(tokens);
    std::vector<int32_t> t((size_t) nt);
    env->GetIntArrayRegion(tokens, 0, nt, reinterpret_cast<jint *>(t.data()));
    sm_score sc{};
    int rc;
    if (scheme == 1) {
        sm_gumbel_params p{alpha, (uint32_t) ctxWidth};
        sm_gumbel_score gs{};
        std::vector<double> per(t.size());
        rc = sm_gumbel_score_weighted(s.data(), s.size(), &p, t.data(), nullptr, t.size(), &gs, per.data());
        sc.n_tokens = gs.n_tokens;
        sc.n_scored = gs.n_scored;
        sc.n_green = (uint32_t) std::count_if(per.begin(), per.end(), [](double v) { return v > 1.0; });
        sc.z = gs.z;
        sc.p_value = gs.p_value;
    } else {
        sm_kgw_params p{gamma, delta, (uint32_t) ctxWidth};
        rc = sm_kgw_score(s.data(), s.size(), &p, t.data(), t.size(), &sc);
    }
    std::fill(s.begin(), s.end(), 0);
    if (rc != 0) {
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "invalid parameters");
        return nullptr;
    }
    const jdouble r[5] = {(double) sc.n_tokens, (double) sc.n_scored, (double) sc.n_green, sc.z, sc.p_value};
    jdoubleArray a = env->NewDoubleArray(5);
    env->SetDoubleArrayRegion(a, 0, 5, r);
    return a;
}

}  // extern "C"
