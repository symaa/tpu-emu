/* End-to-end check of driver + libtpu + device, run inside the guest.
 * Prints one line per check and "ALL TESTS PASSED" at the end. */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../lib/libtpu.h"

static int failures;
static unsigned rng_state = 12345;

static int8_t rnd8(int lo, int hi)
{
	rng_state = rng_state * 1103515245u + 12345u;
	return (int8_t)(lo + (int)((rng_state >> 16) % (unsigned)(hi - lo)));
}

static void check(int ok, const char *fmt, const char *what, long a, long b)
{
	printf("%s  ", ok ? "[ OK ]" : "[FAIL]");
	printf(fmt, what, a, b);
	printf("\n");
	if (!ok)
		failures++;
}

static void test_matmul(tpu_t *t, int M, int K, int N)
{
	int8_t *A = malloc(M * K), *W = malloc(K * N);
	int32_t *C = malloc(M * N * 4), *R = malloc(M * N * 4);
	struct tpu_run run;
	char what[64];

	for (int i = 0; i < M * K; i++) A[i] = rnd8(-128, 128);
	for (int i = 0; i < K * N; i++) W[i] = rnd8(-128, 128);
	int err = tpu_matmul(t, A, W, C, M, K, N, &run);
	tpu_ref_matmul(A, W, R, M, K, N);
	snprintf(what, sizeof(what), "matmul %dx%d @ %dx%d", M, K, K, N);
	check(!err && !memcmp(C, R, M * N * 4), "%-28s error %ld, %ld cycles", what, err, (long)run.cycles);
	free(A); free(W); free(C); free(R);
}

static void test_mlp(tpu_t *t, int batch, const int *dims, int nl, int verbose)
{
	tpu_layer_t L[8];
	int8_t *Ws[8];
	int8_t *X = malloc(batch * dims[0]);
	int8_t *Y = malloc(batch * dims[nl]), *R = malloc(batch * dims[nl]);
	struct tpu_run run;
	char what[64];
	int n = 0;

	for (int i = 0; i < batch * dims[0]; i++) X[i] = rnd8(-128, 128);
	for (int l = 0; l < nl; l++) {
		Ws[l] = malloc(dims[l] * dims[l + 1]);
		for (int i = 0; i < dims[l] * dims[l + 1]; i++) Ws[l][i] = rnd8(-16, 16);
		L[l] = (tpu_layer_t){ Ws[l], dims[l], dims[l + 1], l < nl - 1, 9 };
	}
	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	int err = tpu_mlp(t, X, batch, L, nl, Y, &run);
	clock_gettime(CLOCK_MONOTONIC, &t1);
	tpu_ref_mlp(X, batch, L, nl, R);
	n += snprintf(what + n, sizeof(what) - n, "mlp");
	for (int l = 0; l <= nl; l++)
		n += snprintf(what + n, sizeof(what) - n, "%s%d", l ? "-" : " ", dims[l]);
	n += snprintf(what + n, sizeof(what) - n, " b%d", batch);
	check(!err && !memcmp(Y, R, batch * dims[nl]), "%-28s error %ld, %ld cycles", what, err, (long)run.cycles);
	if (verbose && !err)
		printf("       %u instructions, %llu MACs; cycles: dma_in %u, weights %u, matmul %u, "
		       "activate %u, dma_out %u; wall %.1f ms\n",
		       run.instrs, (unsigned long long)run.macs, run.cyc[0], run.cyc[1], run.cyc[2],
		       run.cyc[3], run.cyc[4],
		       (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6);
	for (int l = 0; l < nl; l++) free(Ws[l]);
	free(X); free(Y); free(R);
}

static void test_driver_rejects(tpu_t *t)
{
	const struct tpu_info *info = tpu_get_info(t);
	struct tpu_run run;
	tpu_prog_t p;
	int err;

	/* read past the end of the mmapped buffer: the driver must refuse */
	tpu_prog_init(&p);
	tpu_emit(&p, TPU_READ_HOST_MEMORY, 0, 0, 0, (1u << 20) - 4, 0, 1, 8, 8);
	tpu_emit(&p, TPU_HALT, 0, 0, 0, 0, 0, 0, 0, 0);
	err = tpu_submit(t, &p, &run);
	check(err == TPU_ERR_VERIFY && run.bad_instr == 0, "%-28s error %ld, bad_instr %ld",
	      "out-of-buffer read refused", err, run.bad_instr);
	tpu_prog_free(&p);

	/* write that wraps around a huge stride */
	tpu_prog_init(&p);
	tpu_emit(&p, TPU_SYNC, 0, 0, 0, 0, 0, 0, 0, 0);
	tpu_emit(&p, TPU_WRITE_HOST_MEMORY, TPU_FLAG_FROM_ACC, 0, 0, 0, 0, 4, info->cols, 0x40000000);
	err = tpu_submit(t, &p, &run);
	check(err == TPU_ERR_VERIFY && run.bad_instr == 1, "%-28s error %ld, bad_instr %ld",
	      "huge-stride write refused", err, run.bad_instr);
	tpu_prog_free(&p);

	/* unknown opcode: passes the driver, rejected by the device */
	tpu_prog_init(&p);
	tpu_emit(&p, 0x7f, 0, 0, 0, 0, 0, 0, 0, 0);
	err = tpu_submit(t, &p, &run);
	check(err == TPU_ERR_BAD_PROGRAM, "%-28s error %ld (%ld)", "bad opcode -> device error", err, 0);
	tpu_prog_free(&p);
}

int main(void)
{
	tpu_t *t = tpu_open(NULL, 1u << 20);
	static const int mnist[] = { 784, 128, 10 }, small[] = { 24, 16, 10 }, deep[] = { 40, 32, 32, 32, 5 };

	if (!t) {
		printf("[FAIL]  tpu_open: %s\n", strerror(errno));
		return 1;
	}
	const struct tpu_info *info = tpu_get_info(t);
	printf("TPU: %ux%u systolic array, UB %u rows, %u accumulator rows, version %#x\n",
	       info->rows, info->cols, info->ub_rows, info->acc_rows, info->version);

	test_matmul(t, 1, 1, 1);
	test_matmul(t, 4, 8, 8);
	test_matmul(t, 7, 13, 5);
	test_matmul(t, 33, 50, 41);
	test_mlp(t, 6, small, 2, 0);
	test_mlp(t, 9, deep, 4, 0);
	test_driver_rejects(t);
	test_matmul(t, 16, 16, 16);              /* still healthy after the errors */
	test_mlp(t, 32, mnist, 2, 1);

	tpu_close(t);
	printf(failures ? "%d TEST(S) FAILED\n" : "ALL TESTS PASSED\n", failures);
	return failures != 0;
}
