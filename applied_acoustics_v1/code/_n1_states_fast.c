
#include <stdint.h>
void decode_n1_states_c(
    int T,
    const double *scores,
    const double *t_avail,
    const int32_t *js,
    uint8_t *emitted,
    uint8_t *state_code
) {
    for (int k = 0; k < 15; ++k) {
        int j = js[k];
        if (j >= 1000) {
            for (int t = 0; t < T; ++t) {
                emitted[t * 15 + k] = 0;
                state_code[t * 15 + k] = 0;
            }
            continue;
        }
        double th = (double)j / 1000.0;
        int occ = 0;
        double ell = -1e9;
        int has_beta = 0;
        double beta = 0.0;
        for (int t = 0; t < T; ++t) {
            double at = t_avail[t];
            if (occ && has_beta && (at - ell >= 10.0) && (at - beta >= 1.0)) {
                occ = 0;
                has_beta = 0;
            }
            double s = scores[t * 15 + k];
            int idx = t * 15 + k;
            if (!occ) {
                state_code[idx] = 0;
                if (s >= th) {
                    emitted[idx] = 1;
                    occ = 1;
                    ell = at;
                    has_beta = 0;
                } else {
                    emitted[idx] = 0;
                }
            } else {
                emitted[idx] = 0;
                state_code[idx] = (at - ell >= 9.0) ? 2 : 1;
                if (s >= th) {
                    has_beta = 0;
                } else if (!has_beta) {
                    has_beta = 1;
                    beta = at;
                }
            }
        }
    }
}
