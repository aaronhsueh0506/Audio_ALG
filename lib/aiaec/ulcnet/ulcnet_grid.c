#include "ulcnet_grid.h"

#include "audio_stft.h"            /* ac_stft_get_mem_size(): the n_fft rule is audiolib's */

int ulcnet_grid_make(const UlcnetGridSpec *spec, UlcnetGrid *grid) {
    AcStftConfig framing;
    if (!grid || !spec) return ULCNET_GRID_ERR_NULL;
    if (spec->sample_rate <= 0) return ULCNET_GRID_ERR_SAMPLE_RATE;
    ac_stft_config_default(&framing, spec->n_fft);
    if (ac_stft_get_mem_size(&framing) == 0u) return ULCNET_GRID_ERR_N_FFT;
    if (spec->delay_depth < ULCNET_GRID_MIN_D || spec->delay_depth > ULCNET_GRID_MAX_D)
        return ULCNET_GRID_ERR_DELAY_DEPTH;
    if (spec->frames_per_call < 1 || spec->frames_per_call > ULCNET_MODEL_MAX_FRAMES_PER_CALL)
        return ULCNET_GRID_ERR_FRAMES_PER_CALL;
    grid->sample_rate = spec->sample_rate;
    grid->n_fft = spec->n_fft;
    grid->hop = spec->n_fft / 2;
    grid->n_bins = spec->n_fft / 2 + 1;
    grid->delay_depth = spec->delay_depth;
    grid->frames_per_call = spec->frames_per_call;
    return ULCNET_GRID_OK;
}

int ulcnet_grid_validate(const UlcnetGrid *grid) {
    UlcnetGridSpec spec;
    UlcnetGrid want;
    int status;
    if (!grid) return ULCNET_GRID_ERR_NULL;
    spec.sample_rate = grid->sample_rate;
    spec.n_fft = grid->n_fft;
    spec.delay_depth = grid->delay_depth;
    spec.frames_per_call = grid->frames_per_call;
    status = ulcnet_grid_make(&spec, &want);
    if (status != ULCNET_GRID_OK) return status;
    return (grid->hop == want.hop && grid->n_bins == want.n_bins)
               ? ULCNET_GRID_OK : ULCNET_GRID_ERR_INCONSISTENT;
}

const char *ulcnet_grid_status_text(int status) {
    switch (status) {
    case ULCNET_GRID_OK:                  return "ok";
    case ULCNET_GRID_ERR_NULL:            return "null pointer";
    case ULCNET_GRID_ERR_SAMPLE_RATE:     return "sample rate must be positive";
    case ULCNET_GRID_ERR_N_FFT:           return "n_fft is not a size the audiolib framing builds";
    case ULCNET_GRID_ERR_DELAY_DEPTH:     return "delay_depth must be in [2, 64]";
    case ULCNET_GRID_ERR_INCONSISTENT:    return "derived grid fields do not match the given ones";
    case ULCNET_GRID_ERR_FRAMES_PER_CALL: return "frames_per_call must be in [1, 64]";
    default:                              return "unknown status";
    }
}
