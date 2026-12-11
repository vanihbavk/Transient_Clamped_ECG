#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define FILTER_TAPS 16
#define TAP_MASK (FILTER_TAPS - 1)
#define NUM_ITERATIONS 100000
#define N_SAMPLES 10000
#define SAMPLE_RATE 250.0f

/*
 * Static ARM Cortex-M4F (FPv4-SP, -O3) instruction-level cycle estimates
 * based on ARM Cortex-M4 Processor Technical Reference Manual (TRM r0p1):
 *   - FIR (16 taps, unrolled/ring-buffered VLDR.F32 + VFMA.F32/VMLA.F32 + index): 52 cycles
 *   - O(1) recursive energy update (2 VMUL.F32 + VADD/VSUB + clamp):             8 cycles
 *   - Envelope update (VABS.F32 + VSUB.F32 + VFMA.F32):                          6 cycles
 *   - Cross-multiplied comparator + hold counter (avoids 2nd VDIV.F32):          6 cycles
 *   - Normalization division (VDIV.F32 + VADD.F32 + VMUL.F32):                  16 cycles
 *   - Tap-weight update (16 taps, VLDR.F32 + VFMA.F32 + VSTR.F32 + index):      56 cycles
 * Total static TRM estimate = 144 cycles (2.25 us at 64 MHz, 0.056% CPU @ 250 Hz).
 * Note: Not measured via on-target DWT->CYCCNT hardware counters on physical silicon.
 */
#define CYCLES_FIR         52
#define CYCLES_ENERGY       8
#define CYCLES_ENVELOPE     6
#define CYCLES_COMPARATOR   6
#define CYCLES_VDIV        16
#define CYCLES_TAP_UPDATE  56

typedef struct {
    float w[FILTER_TAPS];
    float x_buf[FILTER_TAPS];
    int   head;
    float sigma_d;
    float norm_x2;
    int   hold_counter;
    float mu_nominal;
    float mu_min;
    float theta_amp;
    int   hold_samples;
    float delta;
} ClampedNLMS_F32;

static inline int32_t update_envelope_q15_bitshift(int32_t sigma_q15, int32_t abs_d_q15, int shift) {
    return sigma_q15 + ((abs_d_q15 - sigma_q15) >> shift);
}

static inline int32_t update_envelope_qext_bitshift(int32_t acc_qext, int32_t abs_d_q15, int shift) {
    /*
     * Extended-precision multiplier-free accumulator: acc = 2^shift * sigma_q15.
     * Avoids right-shift truncation stalling when |abs_d - sigma| < 2^shift LSBs.
     */
    return acc_qext + abs_d_q15 - (acc_qext >> shift);
}

void clamped_nlms_f32_init(ClampedNLMS_F32 *f) {
    memset(f, 0, sizeof(ClampedNLMS_F32));
    f->head         = 0;
    f->sigma_d      = 0.5f;
    f->norm_x2      = 0.0f;
    f->delta        = 1e-4f;
    f->theta_amp    = 3.0f;
    f->hold_samples = 8;
    f->mu_min       = 1e-4f;
    f->mu_nominal   = 0.002f;
}

static inline float clamped_nlms_f32_process_sample(ClampedNLMS_F32 *f,
                                                    float d_n, float x_n,
                                                    int *is_clamped_out) {
    /* O(1) circular ring buffer: decrement head modulo FILTER_TAPS */
    int new_head = (f->head - 1) & TAP_MASK;
    float old_x = f->x_buf[new_head];
    f->x_buf[new_head] = x_n;
    f->head = new_head;

    /* O(1) recursive sliding-window reference energy */
    f->norm_x2 += (x_n * x_n) - (old_x * old_x);
    if (f->norm_x2 < 0.0f) f->norm_x2 = 0.0f;

    float y_n = 0.0f;
    for (int i = 0; i < FILTER_TAPS; i++) {
        y_n += f->w[i] * f->x_buf[(new_head + i) & TAP_MASK];
    }

    float e_n = d_n - y_n;

    /* Dyadic envelope update (lambda_env = 1/16 = 0.0625f) */
    float abs_d = fabsf(d_n);
    f->sigma_d += (abs_d - f->sigma_d) * 0.0625f;

    /* Cross-multiplied comparator avoids a second hardware VDIV.F32 */
    if (abs_d >= f->theta_amp * (f->sigma_d + f->delta)) {
        f->hold_counter = f->hold_samples;
    }

    float mu_n;
    int is_clamped = 0;
    if (f->hold_counter > 0) {
        mu_n = f->mu_min;
        is_clamped = 1;
        f->hold_counter--;
    } else {
        mu_n = f->mu_nominal;
    }

    float scale = (mu_n / (f->norm_x2 + f->delta)) * e_n;
    for (int i = 0; i < FILTER_TAPS; i++) {
        f->w[i] += scale * f->x_buf[(new_head + i) & TAP_MASK];
    }

    if (is_clamped_out) *is_clamped_out = is_clamped;
    return e_n;
}

static double get_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

int main(int argc, char **argv) {
    ClampedNLMS_F32 filter;
    clamped_nlms_f32_init(&filter);

    int test_samples = N_SAMPLES;
    int clamp_count = 0;
    int dummy_clamped = 0;

    int32_t sigma_q15 = (int32_t)(0.25f * 32768.0f);
    float   sigma_f32 = 0.25f;
    float   max_q15_error = 0.0f;
    float   max_single_step_q15_error = 0.0f;
    float   max_energy_error = 0.0f;

    /* Also verify >> 6 (fs=1000 Hz) naive Q15 deadband vs extended Q(15+6) accumulator */
    int32_t sigma_q15_1k_naive = (int32_t)(0.05f * 32768.0f);
    int32_t acc_qext_1k = sigma_q15_1k_naive << 6;
    float   sigma_f32_1k = 0.05f;
    float   max_q15_1k_naive_err = 0.0f;
    float   max_qext_1k_err = 0.0f;

    for (int i = 0; i < test_samples; i++) {
        int beat_phase = i % 250;
        float ecg_clean = 0.0f;
        if (beat_phase >= 0 && beat_phase < 4) {
            ecg_clean = (float)beat_phase * 0.375f;
        } else if (beat_phase >= 4 && beat_phase < 8) {
            ecg_clean = 1.5f - (float)(beat_phase - 4) * 0.45f;
        } else if (beat_phase >= 8 && beat_phase < 12) {
            ecg_clean = -0.3f + (float)(beat_phase - 8) * 0.075f;
        } else if (beat_phase >= 30 && beat_phase < 70) {
            ecg_clean = 0.20f * sinf(3.14159f * (float)(beat_phase - 30) / 40.0f);
        }

        float x_ref = 0.35f * sinf(0.05f * (float)i);
        float art_d = 0.35f * sinf(0.05f * (float)i + 0.2f);
        float d_in = ecg_clean + art_d;

        int is_c = 0;
        clamped_nlms_f32_process_sample(&filter, d_in, x_ref, &is_c);
        if (is_c) clamp_count++;

        float direct_energy = 0.0f;
        for (int k = 0; k < FILTER_TAPS; k++) {
            direct_energy += filter.x_buf[k] * filter.x_buf[k];
        }
        float energy_err = fabsf(filter.norm_x2 - direct_energy);
        if (energy_err > max_energy_error) max_energy_error = energy_err;

        float abs_d_f = 0.5f * fabsf(d_in);
        int32_t abs_d_q15 = (int32_t)(abs_d_f * 32768.0f);
        if (abs_d_q15 > 32767) abs_d_q15 = 32767;
        if (abs_d_q15 < 0) abs_d_q15 = 0;

        int32_t diff_q15 = abs_d_q15 - sigma_q15;
        int32_t next_sigma_q15 = update_envelope_q15_bitshift(sigma_q15, abs_d_q15, 4);
        int32_t shift_step = next_sigma_q15 - sigma_q15;
        int32_t exact_div_step = (int32_t)((float)diff_q15 * (1.0f / 16.0f));
        float single_step_err = fabsf((float)(shift_step - exact_div_step)) / 32768.0f;
        if (single_step_err > max_single_step_q15_error) {
            max_single_step_q15_error = single_step_err;
        }

        sigma_q15 = next_sigma_q15;
        sigma_f32 += (abs_d_f - sigma_f32) * 0.0625f;

        float q15_as_float = (float)sigma_q15 / 32768.0f;
        float err = fabsf(q15_as_float - sigma_f32);
        if (err > max_q15_error) max_q15_error = err;

        /* 1000 Hz (shift = 6) small-signal test */
        float small_abs = 0.06f + 0.02f * fabsf(sinf(0.03f * (float)i));
        int32_t small_q15 = (int32_t)(small_abs * 32768.0f);
        sigma_q15_1k_naive = update_envelope_q15_bitshift(sigma_q15_1k_naive, small_q15, 6);
        acc_qext_1k = update_envelope_qext_bitshift(acc_qext_1k, small_q15, 6);
        sigma_f32_1k += (small_abs - sigma_f32_1k) * (1.0f / 64.0f);
        float err_naive = fabsf((float)sigma_q15_1k_naive / 32768.0f - sigma_f32_1k);
        float err_ext = fabsf((float)(acc_qext_1k >> 6) / 32768.0f - sigma_f32_1k);
        if (err_naive > max_q15_1k_naive_err) max_q15_1k_naive_err = err_naive;
        if (err_ext > max_qext_1k_err) max_qext_1k_err = err_ext;
    }

    int q15_verified = (max_q15_error < 0.0005f && max_single_step_q15_error <= 3.1e-5f) ? 1 : 0;
    int energy_verified = (max_energy_error < 1e-4f) ? 1 : 0;

    /* Optional real-signal binary float64 parity stream: argv[1] = d_x_bin, argv[2] = e_out_bin */
    double real_max_abs_diff = -1.0;
    double real_rmse = -1.0;
    int real_samples = 0;
    if (argc >= 3) {
        FILE *fin = fopen(argv[1], "rb");
        FILE *fref = fopen(argv[2], "rb");
        if (!fin || !fref) {
            fprintf(stderr, "Error: failed to open parity input files (%s, %s)\n", argv[1], argv[2]);
            if (fin) fclose(fin);
            if (fref) fclose(fref);
            return 1;
        }
        ClampedNLMS_F32 rf;
        clamped_nlms_f32_init(&rf);
        double pair[2];
        double ref_e;
        double sum_sq = 0.0;
        while (fread(pair, sizeof(double), 2, fin) == 2 && fread(&ref_e, sizeof(double), 1, fref) == 1) {
            float e_c = clamped_nlms_f32_process_sample(&rf, (float)pair[0], (float)pair[1], &dummy_clamped);
            double diff = fabs((double)e_c - ref_e);
            if (diff > real_max_abs_diff) real_max_abs_diff = diff;
            sum_sq += diff * diff;
            real_samples++;
        }
        if (real_samples > 0) real_rmse = sqrt(sum_sq / (double)real_samples);
        fclose(fin);
        fclose(fref);
    }

    /* Precompute benchmark inputs outside timed loop so sinf/cosf are excluded */
    static float d_bench[NUM_ITERATIONS];
    static float x_bench[NUM_ITERATIONS];
    for (int i = 0; i < NUM_ITERATIONS; i++) {
        d_bench[i] = 0.8f * sinf(0.05f * (float)i) + 0.2f * cosf(0.02f * (float)i);
        x_bench[i] = 0.3f * sinf(0.05f * (float)i);
    }

    volatile float sink = 0.0f;
    double t_start = get_time_ns();
    for (int i = 0; i < NUM_ITERATIONS; i++) {
        sink += clamped_nlms_f32_process_sample(&filter, d_bench[i], x_bench[i], &dummy_clamped);
    }
    double t_end = get_time_ns();
    (void)sink;
    double ns_per_sample = (t_end - t_start) / (double)NUM_ITERATIONS;

    int macs_direct_3m     = 48;
    int muls_recursive_o1  = 35;
    int macs_recursive_o1  = 34;
    int cycles_fir         = CYCLES_FIR;
    int cycles_energy      = CYCLES_ENERGY;
    int cycles_envelope    = CYCLES_ENVELOPE;
    int cycles_comparator  = CYCLES_COMPARATOR;
    int cycles_vdiv        = CYCLES_VDIV;
    int cycles_tap_update  = CYCLES_TAP_UPDATE;
    int cycles_m4f = cycles_fir + cycles_energy + cycles_envelope
                   + cycles_comparator + cycles_vdiv + cycles_tap_update;
    double us_m4f_64mhz = (double)cycles_m4f / 64.0;
    double cpu_duty_pct = (us_m4f_64mhz / 4000.0) * 100.0;
    float clamp_duty_pct = (float)clamp_count / (float)test_samples * 100.0f;

    printf("Validation: samples=%d, clamp_duty=%.1f%%, modeled_cycles_m4f=%d, "
           "exec_time_us=%.2f, cpu_util_250hz=%.3f%%, ram_bytes=%zu\n",
           test_samples, clamp_duty_pct, cycles_m4f, us_m4f_64mhz, cpu_duty_pct, sizeof(ClampedNLMS_F32));
    printf("Host gcc -O3 clean kernel latency: %.2f ns/sample\n", ns_per_sample);
    printf("Q15 bit-shift (>>4) envelope verification: max_error=%.6f, max_single_step_error=%.6f, verified=%s\n",
           max_q15_error, max_single_step_q15_error, q15_verified ? "true" : "false");
    printf("1000 Hz (>>6) Q15 naive max_error=%.6f vs extended Q(15+6) max_error=%.6f\n",
           max_q15_1k_naive_err, max_qext_1k_err);
    if (real_samples > 0) {
        printf("MIT-BIH+NSTDB f32 vs Py f64 parity (%d samples): max_abs_diff=%.3e, rmse=%.3e\n",
               real_samples, real_max_abs_diff, real_rmse);
    }

    FILE *fp = fopen("docs/profiling_results.json", "w");
    if (!fp) fp = fopen("../docs/profiling_results.json", "w");
    if (!fp) fp = fopen("../../docs/profiling_results.json", "w");
    if (!fp) {
        fprintf(stderr, "Error: unable to open docs/profiling_results.json for writing\n");
        return 1;
    }
    fprintf(fp, "{\n");
    fprintf(fp, "  \"cycle_estimation_method\": \"static_trm_instruction_accounting_not_dwt_cyccnt\",\n");
    fprintf(fp, "  \"compiler_host\": \"gcc -O3 -Wall -Wextra -std=c99\",\n");
    fprintf(fp, "  \"arithmetic_mode\": \"float32_fpu_with_q15_envelope_parity\",\n");
    fprintf(fp, "  \"ring_buffer_o1\": true,\n");
    fprintf(fp, "  \"macs_direct_3m\": %d,\n", macs_direct_3m);
    fprintf(fp, "  \"macs_recursive_o1\": %d,\n", macs_recursive_o1);
    fprintf(fp, "  \"muls_recursive_o1\": %d,\n", muls_recursive_o1);
    fprintf(fp, "  \"cycles_fir\": %d,\n", cycles_fir);
    fprintf(fp, "  \"cycles_energy\": %d,\n", cycles_energy);
    fprintf(fp, "  \"cycles_envelope\": %d,\n", cycles_envelope);
    fprintf(fp, "  \"cycles_comparator\": %d,\n", cycles_comparator);
    fprintf(fp, "  \"cycles_vdiv\": %d,\n", cycles_vdiv);
    fprintf(fp, "  \"cycles_tap_update\": %d,\n", cycles_tap_update);
    fprintf(fp, "  \"float32_cycles_m4\": %d,\n", cycles_m4f);
    fprintf(fp, "  \"float32_exec_time_us\": %.2f,\n", us_m4f_64mhz);
    fprintf(fp, "  \"float32_m4_cpu_load_pct\": %.3f,\n", cpu_duty_pct);
    fprintf(fp, "  \"float32_ram_bytes\": %zu,\n", sizeof(ClampedNLMS_F32));
    fprintf(fp, "  \"host_latency_ns_f32\": %.2f,\n", ns_per_sample);
    fprintf(fp, "  \"clamp_duty_validation_pct\": %.1f,\n", clamp_duty_pct);
    fprintf(fp, "  \"recursive_energy_max_error\": %.8f,\n", max_energy_error);
    fprintf(fp, "  \"recursive_energy_verified\": %s,\n", energy_verified ? "true" : "false");
    fprintf(fp, "  \"q15_bitshift_max_single_step_error\": %.6f,\n", max_single_step_q15_error);
    fprintf(fp, "  \"q15_bitshift_max_error\": %.6f,\n", max_q15_error);
    fprintf(fp, "  \"q15_bitshift_verified\": %s,\n", q15_verified ? "true" : "false");
    fprintf(fp, "  \"q15_1khz_naive_max_error\": %.6f,\n", max_q15_1k_naive_err);
    fprintf(fp, "  \"qext_1khz_max_error\": %.6f,\n", max_qext_1k_err);
    fprintf(fp, "  \"real_parity_samples\": %d,\n", real_samples);
    fprintf(fp, "  \"real_parity_max_abs_diff\": %.8e,\n", real_max_abs_diff > 0 ? real_max_abs_diff : 0.0);
    fprintf(fp, "  \"real_parity_rmse\": %.8e\n", real_rmse > 0 ? real_rmse : 0.0);
    fprintf(fp, "}\n");
    fclose(fp);

    return 0;
}
