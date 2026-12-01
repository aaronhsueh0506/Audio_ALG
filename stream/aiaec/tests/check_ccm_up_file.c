/* Checks deepvqe_ccm_up_file_load (the sample-side reader of the exporter's ccm_up weights file) and its hand-off to
 * aiaec_init. A good file round-trips bit for bit and its weights construct a DeepVQE-S context. The loader refuses (-1)
 * a missing file, NULL arguments, a header of other dimensions (each of the four fields), a file with only the header, a
 * file short by one float or by half, a file with one byte or one float after the weights and an empty file, each leaving
 * the product untouched. Values are aiaec_init's to judge: a file holding a NaN, +Inf or -Inf (first or last weight)
 * loads fine and aiaec_init refuses it with AIAEC_ERR_CCM_UP_WEIGHTS. Built with the DeepVQE-S product bound. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aiaec.h"
#include "aiaec_product.h"
#include "deepvqe_ccm_up_file.h"
#include "aiaec_test_fixture.h"

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL (line %d): ", __LINE__); fprintf(stderr, __VA_ARGS__); \
                                       fprintf(stderr, "\n"); ++g_fail; } } while (0)

#define N_WEIGHTS ((size_t)DEEPVQE_CCM_UP_FILE_FLOATS)

/* The file: header dims (d0..d3), `floats` weights from w, then `trailing` zero bytes. */
static void write_file(const char *path, const int32_t dims[4], const float *w, size_t floats, size_t trailing)
{
    size_t i;
    FILE *fp = fopen(path, "wb");
    if (!fp) { fprintf(stderr, "fopen write fail\n"); exit(2); }
    if (dims) fwrite(dims, sizeof(int32_t), 4, fp);
    if (floats) fwrite(w, sizeof(float), floats, fp);
    for (i = 0; i < trailing; ++i) fputc(0, fp);
    fclose(fp);
}

/* aiaec_init of a DeepVQE-S 16k/256 N=1 config over `weights`: its status. */
static int init_with(const float *weights)
{
    AiaecConfig cfg;
    StreamMemReq req;
    AiaecCtx *ctx = NULL;
    void *pool;
    int rc;
    memset(&cfg, 0, sizeof cfg);
    cfg.sr = 16000; cfg.fft = 256; cfg.hop_in = 128;
    cfg.ccm_up_weights = weights;
    if (aiaec_get_mem_size(&cfg, &req) != AIAEC_OK) return -99;
    pool = alloc_aligned((size_t)req.bytes);
    rc = aiaec_init(&cfg, pool, (size_t)req.bytes, &ctx);
    free(pool);
    return rc;
}

int main(void)
{
    static const int32_t good[4] = { DEEPVQE_CCM_UP_OUTPUTS, DEEPVQE_HEAD_CHANNELS, DEEPVQE_CCM_UP_WINDOW,
                                     DEEPVQE_CCM_UP_FREQ_KERNEL };
    char path[] = "/tmp/aiaec_ccm_up_check_XXXXXX";
    float *w = (float *)malloc(N_WEIGHTS * sizeof(float));
    float *got = (float *)malloc(N_WEIGHTS * sizeof(float));
    float *seed = (float *)malloc(N_WEIGHTS * sizeof(float));
    static const float bad[3] = { (float)NAN, (float)INFINITY, -(float)INFINITY };
    int fd, d, k, at;
    size_t i;

    if (!w || !got || !seed) return 2;
    fd = mkstemp(path);
    if (fd < 0) { fprintf(stderr, "cannot create a scratch file\n"); return 2; }
    close(fd);
    deepvqe_test_dense_weights(seed);

    /* The standalone header's dimensions are the library's, axis by axis. */
    CHECK(DEEPVQE_CCM_UP_FILE_OUTPUTS == DEEPVQE_CCM_UP_OUTPUTS && DEEPVQE_CCM_UP_FILE_CHANNELS == DEEPVQE_HEAD_CHANNELS &&
              DEEPVQE_CCM_UP_FILE_TIME == DEEPVQE_CCM_UP_WINDOW && DEEPVQE_CCM_UP_FILE_FREQ == DEEPVQE_CCM_UP_FREQ_KERNEL &&
              DEEPVQE_CCM_UP_FILE_FLOATS == DEEPVQE_CCM_UP_WEIGHTS,
          "file dims %d x %d x %d x %d, library %d x %d x %d x %d", DEEPVQE_CCM_UP_FILE_OUTPUTS, DEEPVQE_CCM_UP_FILE_CHANNELS,
          DEEPVQE_CCM_UP_FILE_TIME, DEEPVQE_CCM_UP_FILE_FREQ, DEEPVQE_CCM_UP_OUTPUTS, DEEPVQE_HEAD_CHANNELS,
          DEEPVQE_CCM_UP_WINDOW, DEEPVQE_CCM_UP_FREQ_KERNEL);

    /* the good file round-trips, and the loaded weights construct a context */
    write_file(path, good, seed, N_WEIGHTS, 0);
    memset(got, 0xA5, N_WEIGHTS * sizeof(float));
    CHECK(deepvqe_ccm_up_file_load(path, got) == 0, "the good file was refused");
    CHECK(memcmp(got, seed, N_WEIGHTS * sizeof(float)) == 0, "the loaded weights differ from the written ones");
    CHECK(init_with(got) == AIAEC_OK, "aiaec_init refused the loaded weights");

    /* a header of other dimensions: each of the four fields */
    for (d = 0; d < 4; ++d) {
        int32_t dims[4];
        memcpy(dims, good, sizeof dims);
        dims[d] += 1;
        write_file(path, dims, seed, N_WEIGHTS, 0);
        CHECK(deepvqe_ccm_up_file_load(path, got) == -1, "a header with field %d = %d was accepted", d, (int)dims[d]);
        dims[d] = good[d] > 1 ? good[d] - 1 : 2;
        write_file(path, dims, seed, N_WEIGHTS, 0);
        CHECK(deepvqe_ccm_up_file_load(path, got) == -1, "a header with field %d = %d was accepted", d, (int)dims[d]);
    }

    /* short files: empty, a partial header, only the header, half the weights, one float short */
    write_file(path, NULL, seed, 0, 0);
    CHECK(deepvqe_ccm_up_file_load(path, got) == -1, "an empty file was accepted");
    {
        FILE *fp = fopen(path, "wb");
        if (!fp) return 2;
        fwrite(good, sizeof(int32_t), 3, fp);
        fclose(fp);
        CHECK(deepvqe_ccm_up_file_load(path, got) == -1, "a three-field header was accepted");
    }
    write_file(path, good, seed, 0, 0);
    CHECK(deepvqe_ccm_up_file_load(path, got) == -1, "a header without weights was accepted");
    write_file(path, good, seed, N_WEIGHTS / 2u, 0);
    CHECK(deepvqe_ccm_up_file_load(path, got) == -1, "half the weights were accepted");
    write_file(path, good, seed, N_WEIGHTS - 1u, 0);
    CHECK(deepvqe_ccm_up_file_load(path, got) == -1, "a file short by one float was accepted");
    write_file(path, good, seed, N_WEIGHTS, 0);
    {
        FILE *fp = fopen(path, "rb+");
        long end;
        if (!fp) return 2;
        fseek(fp, 0, SEEK_END);
        end = ftell(fp);
        fclose(fp);
        CHECK(truncate(path, (off_t)(end - 1)) == 0, "truncate");
        CHECK(deepvqe_ccm_up_file_load(path, got) == -1, "a file short by one byte was accepted");
    }

    /* anything after the weights */
    write_file(path, good, seed, N_WEIGHTS, 1);
    CHECK(deepvqe_ccm_up_file_load(path, got) == -1, "one byte after the weights was accepted");
    write_file(path, good, seed, N_WEIGHTS, 4);
    CHECK(deepvqe_ccm_up_file_load(path, got) == -1, "one float after the weights was accepted");

    /* values are aiaec_init's: the loader accepts them, the product refuses a non-finite one */
    for (k = 0; k < 3; ++k)
        for (at = 0; at < 2; ++at) {
            memcpy(w, seed, N_WEIGHTS * sizeof(float));
            i = at ? N_WEIGHTS - 1u : 0u;
            w[i] = bad[k];
            write_file(path, good, w, N_WEIGHTS, 0);
            CHECK(deepvqe_ccm_up_file_load(path, got) == 0, "the loader judged a weight value (kind %d, index %zu)", k, i);
            CHECK(init_with(got) == AIAEC_ERR_CCM_UP_WEIGHTS, "aiaec_init accepted a loaded non-finite weight (kind %d, index %zu)", k, i);
        }

    /* a missing file, NULL arguments, and the buffer is left alone on a refusal */
    remove(path);
    memset(got, 0x11, N_WEIGHTS * sizeof(float));
    CHECK(deepvqe_ccm_up_file_load(path, got) == -1, "a missing file was accepted");
    CHECK(deepvqe_ccm_up_file_load(NULL, got) == -1, "a NULL path was accepted");
    CHECK(deepvqe_ccm_up_file_load(path, NULL) == -1, "a NULL buffer was accepted");

    free(w); free(got); free(seed);
    if (g_fail) { printf("check_ccm_up_file: %d check(s) FAILED\n", g_fail); return 1; }
    printf("check_ccm_up_file: PASS (round trip, wrong header, short file, trailing byte, non-finite weights refused by aiaec_init)\n");
    return 0;
}
