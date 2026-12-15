/*
 * libtpu: user-space library for the tpu driver (layer 2 of tpu-emu).
 *
 * A C program runs on the (virtual) CPU as usual and calls these functions
 * for matrix work; the library turns each call into a TPU program, hands it
 * to the driver (/dev/tpuN) and returns when the TPU is done.  Same split as
 * CUDA: the host program is ordinary C, only the kernels run on the device.
 *
 *   tpu_t *t = tpu_open(NULL, 0);
 *   tpu_matmul(t, A, W, C, M, K, N, &stats);     C (int32) = A (int8) x W (int8)
 *   tpu_close(t);
 */
#ifndef LIBTPU_H
#define LIBTPU_H

#include <stddef.h>
#include <stdint.h>

#include "../driver/tpu_uapi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------- ISA */

enum tpu_op {
	TPU_HALT = 0x00,
	TPU_READ_HOST_MEMORY = 0x01,   /* host_off, ub_row, rows, cols, stride */
	TPU_READ_WEIGHTS = 0x02,       /* host_off, rows, cols, stride */
	TPU_MATMUL = 0x03,             /* ub_row, acc_row, rows        flags: ACCUMULATE */
	TPU_ACTIVATE = 0x04,           /* acc_row, ub_row, rows        func, shift */
	TPU_WRITE_HOST_MEMORY = 0x05,  /* src_row, host_off, rows, cols, stride  flags: FROM_ACC */
	TPU_SYNC = 0x06,
};
#define TPU_FLAG_ACCUMULATE 0x01
#define TPU_FLAG_FROM_ACC   0x02
#define TPU_FUNC_NONE 0
#define TPU_FUNC_RELU 1
#define TPU_INSTR_SIZE 32

/* A program under construction.  Host addresses in it are offsets into the
 * device buffer (the driver relocates them). */
typedef struct {
	uint8_t *code;
	uint32_t count, cap;
} tpu_prog_t;

void tpu_prog_init(tpu_prog_t *p);
void tpu_prog_free(tpu_prog_t *p);
int tpu_emit(tpu_prog_t *p, int op, int flags, int func, int shift,
	     uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4);

/* ---------------------------------------------------------------- device */

typedef struct tpu tpu_t;

/* path NULL = $TPU_DEVICE or /dev/tpu0; buf_size 0 = 1 MiB (max TPU_MAX_BUF) */
tpu_t *tpu_open(const char *path, size_t buf_size);
void tpu_close(tpu_t *t);
const struct tpu_info *tpu_get_info(const tpu_t *t);

/* Bump allocator inside the shared DMA buffer.  Returns NULL when full. */
void *tpu_alloc(tpu_t *t, size_t n);
uint32_t tpu_offset(const tpu_t *t, const void *p);
void tpu_free_all(tpu_t *t);

/* Run a program.  Returns 0 on success, -1 with errno set on a system error,
 * or the positive enum tpu_error code.  *run receives the statistics. */
int tpu_submit(tpu_t *t, const tpu_prog_t *p, struct tpu_run *run);
const char *tpu_strerror(int err);

/* ---------------------------------------------------------------- BLAS-like */

/* C[M][N] (int32) = A[M][K] (int8) x W[K][N] (int8), all row-major. */
int tpu_matmul(tpu_t *t, const int8_t *A, const int8_t *W, int32_t *C,
	       int M, int K, int N, struct tpu_run *run);

/* One int8 dense layer: y = requantize(act(x @ W), shift). */
typedef struct {
	const int8_t *W;       /* K x N, row-major */
	int K, N;
	int relu;
	int shift;             /* arithmetic right shift, round half up, clamp to int8 */
} tpu_layer_t;

/* Y[M][last N] = layers applied to X[M][K]; activations stay on the chip.
 * Needs a square array (rows == cols). */
int tpu_mlp(tpu_t *t, const int8_t *X, int M, const tpu_layer_t *layers, int nlayers,
	    int8_t *Y, struct tpu_run *run);

/* CPU reference implementations, for checking results. */
void tpu_ref_matmul(const int8_t *A, const int8_t *W, int32_t *C, int M, int K, int N);
void tpu_ref_mlp(const int8_t *X, int M, const tpu_layer_t *layers, int nlayers, int8_t *Y);
int8_t tpu_requantize(int64_t v, int shift);

#ifdef __cplusplus
}
#endif
#endif
