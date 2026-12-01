/* Reads the DeepVQE-S ccm_up weights file, which the exporter writes beside the graph (<graph>.ccm_up.bin; next to the
 * graph file in the sample's model directory, deepvqes/ccm_up.bin), into a caller buffer for AiaecConfig.ccm_up_weights.
 * Sample-side and header-only: no library archive reads a file. The file is int32 36, 32, 4, 3 (outputs, head channels,
 * time, frequency), then that many float32 weights in that row-major order, and nothing after. It belongs to the graph
 * exported with it (the graph's JSON records its sha256); nothing on the board can check the pairing. */

#ifndef DEEPVQE_CCM_UP_FILE_H
#define DEEPVQE_CCM_UP_FILE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The header's four dimensions (the library's DEEPVQE_CCM_UP_OUTPUTS, DEEPVQE_HEAD_CHANNELS, DEEPVQE_CCM_UP_WINDOW and
 * DEEPVQE_CCM_UP_FREQ_KERNEL; this header stands alone, the tests pin the two). */
#define DEEPVQE_CCM_UP_FILE_OUTPUTS  36
#define DEEPVQE_CCM_UP_FILE_CHANNELS 32
#define DEEPVQE_CCM_UP_FILE_TIME     4
#define DEEPVQE_CCM_UP_FILE_FREQ     3
#define DEEPVQE_CCM_UP_FILE_FLOATS \
    (DEEPVQE_CCM_UP_FILE_OUTPUTS * DEEPVQE_CCM_UP_FILE_CHANNELS * DEEPVQE_CCM_UP_FILE_TIME * DEEPVQE_CCM_UP_FILE_FREQ)

/* weights gets DEEPVQE_CCM_UP_FILE_FLOATS floats. 0, or -1 on an open failure, a header of other dimensions, a short
 * read or a byte after the weights. The values are checked by aiaec_init. */
static inline int deepvqe_ccm_up_file_load(const char *path, float *weights)
{
    static const int32_t dims[4] = { DEEPVQE_CCM_UP_FILE_OUTPUTS, DEEPVQE_CCM_UP_FILE_CHANNELS,
                                     DEEPVQE_CCM_UP_FILE_TIME, DEEPVQE_CCM_UP_FILE_FREQ };
    FILE *fp;
    int32_t hdr[4];
    int rc;

    if (!path || !weights) return -1;
    fp = fopen(path, "rb");
    if (!fp) return -1;
    rc = fread(hdr, sizeof(int32_t), 4, fp) == 4 && memcmp(hdr, dims, sizeof dims) == 0 &&
                 fread(weights, sizeof(float), (size_t)DEEPVQE_CCM_UP_FILE_FLOATS, fp) ==
                     (size_t)DEEPVQE_CCM_UP_FILE_FLOATS &&
                 fgetc(fp) == EOF && !ferror(fp)
             ? 0 : -1;
    fclose(fp);
    return rc;
}

#ifdef __cplusplus
}
#endif

#endif /* DEEPVQE_CCM_UP_FILE_H */
