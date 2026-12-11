/*
 * ARM64 ISA detection via getauxval(AT_HWCAP/AT_HWCAP2) with a
 * /proc/cpuinfo "Features" fallback, plus big.LITTLE topology probing
 * through cpufreq sysfs.
 */
#include "arpl_isa_detect.h"

#include <stdio.h>
#include <string.h>

#if defined(__aarch64__)
#include <sys/auxv.h>

#ifndef AT_HWCAP
#define AT_HWCAP  16
#endif
#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif

/* Define the bits ourselves: older NDK sysroots may lack the constants. */
#define ARPL_HWCAP_FPHP     (1u << 9)   /* FEAT_FP16 (half-precision FP)  */
#define ARPL_HWCAP_ASIMDDP  (1u << 20)  /* FEAT_DotProd (sdot/udot)       */
#define ARPL_HWCAP2_I8MM    (1u << 13)  /* FEAT_I8MM (smmla/usmmla)       */
#define ARPL_HWCAP2_BF16    (1u << 14)  /* FEAT_BF16                      */
#define ARPL_HWCAP2_SME2    (1u << 23)  /* FEAT_SME2                      */

/*
 * Fallback: scan the "Features" line of /proc/cpuinfo for an exact
 * whitespace-delimited token (e.g. "i8mm", "asimddp").
 */
static bool cpuinfo_has_feature(const char *feat) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return false;

    bool found = false;
    size_t flen = strlen(feat);
    char line[1024];

    while (!found && fgets(line, sizeof(line), f)) {
        if (strncmp(line, "Features", 8) != 0) continue;
        const char *p = strchr(line, ':');
        if (!p) continue;
        p++;
        while (*p) {
            while (*p == ' ' || *p == '\t') p++;
            const char *start = p;
            while (*p && *p != ' ' && *p != '\t' && *p != '\n') p++;
            if ((size_t)(p - start) == flen &&
                strncmp(start, feat, flen) == 0) {
                found = true;
                break;
            }
        }
    }
    fclose(f);
    return found;
}

static bool hwcap_bit(unsigned long type, unsigned long mask,
                      const char *cpuinfo_name) {
    unsigned long caps = getauxval(type);
    if (caps != 0) {
        return (caps & mask) != 0;
    }
    /* getauxval failed or returned nothing — fall back to /proc/cpuinfo. */
    return cpuinfo_has_feature(cpuinfo_name);
}
#endif /* __aarch64__ */

bool arpl_isa_has_sdot(void) {
#if defined(__aarch64__)
    return hwcap_bit(AT_HWCAP, ARPL_HWCAP_ASIMDDP, "asimddp");
#else
    return false;
#endif
}

bool arpl_isa_has_fp16(void) {
#if defined(__aarch64__)
    return hwcap_bit(AT_HWCAP, ARPL_HWCAP_FPHP, "fphp");
#else
    return false;
#endif
}

bool arpl_isa_has_i8mm(void) {
#if defined(__aarch64__)
    return hwcap_bit(AT_HWCAP2, ARPL_HWCAP2_I8MM, "i8mm");
#else
    return false;
#endif
}

bool arpl_isa_has_bf16(void) {
#if defined(__aarch64__)
    return hwcap_bit(AT_HWCAP2, ARPL_HWCAP2_BF16, "bf16");
#else
    return false;
#endif
}

bool arpl_isa_has_sme2(void) {
#if defined(__aarch64__)
    return hwcap_bit(AT_HWCAP2, ARPL_HWCAP2_SME2, "sme2");
#else
    return false;
#endif
}

/* ── CPU topology via cpufreq sysfs ────────────────────────────────────── */

#define ARPL_MAX_CPUS 32

int arpl_cpu_max_mhz(int cpu_index) {
    char path[128];
    snprintf(path, sizeof(path),
             "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq",
             cpu_index);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int khz = 0;
    if (fscanf(f, "%d", &khz) != 1) khz = 0;
    fclose(f);
    return khz / 1000; /* kHz → MHz */
}

int arpl_cpu_count_by_freq(int *out_big, int *out_mid, int *out_little) {
    if (out_big)    *out_big    = 0;
    if (out_mid)    *out_mid    = 0;
    if (out_little) *out_little = 0;

    int freqs[ARPL_MAX_CPUS];
    int n_cpu = 0;
    int misses = 0;

    for (int i = 0; i < ARPL_MAX_CPUS && misses < 4; i++) {
        int mhz = arpl_cpu_max_mhz(i);
        if (mhz <= 0) {
            misses++;          /* tolerate offline / hotplugged cores */
            continue;
        }
        freqs[n_cpu++] = mhz;
    }
    if (n_cpu == 0) return 0;

    int max_freq = 0;
    for (int i = 0; i < n_cpu; i++)
        if (freqs[i] > max_freq) max_freq = freqs[i];

    /* big: >= 90 % of max; little: < 60 % of max; mid: in between. */
    for (int i = 0; i < n_cpu; i++) {
        if (freqs[i] * 10 >= max_freq * 9) {
            if (out_big) (*out_big)++;
        } else if (freqs[i] * 10 < max_freq * 6) {
            if (out_little) (*out_little)++;
        } else {
            if (out_mid) (*out_mid)++;
        }
    }
    return n_cpu;
}
