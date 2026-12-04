/* A model other than the hybrid one is refused before any AEC is built, with aiaec_get_mem_size()'s codes. */
#include <stdio.h>
#include <stdlib.h>

#include "aiaec_front.h"
#include "stream_test.h"

enum { N = 256 };

int main(void) {
    static const struct { int model_id; int want; const char *what; } bad[] = {
        { AIAEC_MODEL_ID_E2E, AIAEC_ERR_INPUT_KIND, "e2e model (takes no residual)" },
        { 0, AIAEC_ERR_MODEL_ID, "model NONE" },
        { 999, AIAEC_ERR_MODEL_ID, "model 999" },
    };
    void *p;
    size_t i;
    if (posix_memalign(&p, 16, 4096) != 0) abort();
    for (i = 0; i < sizeof bad / sizeof bad[0]; ++i) {
        AiaecConfig g;
        StreamMemReq req;
        AiaecFront *f = (AiaecFront *)p;
        int rc;
        g.sr = 16000; g.fft = 256; g.hop_in = N; g.model_id = bad[i].model_id;
        CHECK(aiaec_front_get_mem_size(&g, &req) == bad[i].want, "%s: the front must report no pool", bad[i].what);
        rc = aiaec_front_init(&g, p, 4096, &f);
        CHECK(f == NULL && rc == bad[i].want, "%s: init must be refused with %d (rc %d)", bad[i].what, bad[i].want, rc);
    }
    free(p);
    return stream_test_summary("test_front_refusal", NULL, NULL);
}
