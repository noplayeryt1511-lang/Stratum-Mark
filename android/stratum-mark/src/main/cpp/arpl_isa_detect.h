/*
 * ARM64 ISA-extension and CPU-topology detection for ARPL.
 * Primary source: getauxval(AT_HWCAP / AT_HWCAP2).
 * Fallback:       the "Features" line of /proc/cpuinfo.
 */
#pragma once
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

bool arpl_isa_has_sdot(void);   /* HWCAP_ASIMDDP (1u<<20) / "asimddp" */
bool arpl_isa_has_fp16(void);   /* HWCAP_FPHP    (1u<<9)  / "fphp"    */
bool arpl_isa_has_i8mm(void);   /* HWCAP2_I8MM   (1u<<13) / "i8mm"    */
bool arpl_isa_has_bf16(void);   /* HWCAP2_BF16   (1u<<14) / "bf16"    */
bool arpl_isa_has_sme2(void);   /* HWCAP2_SME2   (1u<<23) / "sme2"    */

/*
 * Classify cores by cpuinfo_max_freq into big / mid / little clusters.
 * Returns the total number of cores found (0 if sysfs is unreadable).
 * Any out-pointer may be NULL.
 */
int arpl_cpu_count_by_freq(int *out_big, int *out_mid, int *out_little);

/* Max frequency of cpu<N> in MHz, or 0 if unknown. */
int arpl_cpu_max_mhz(int cpu_index);

#ifdef __cplusplus
}
#endif
