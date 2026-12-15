/* Template for your own program: compare the TPU with the CPU on one matmul.
 *
 *   guest/add.sh examples/my_matmul.c
 *   guest/run.sh --run my_matmul
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "libtpu.h"

#define M 64
#define K 100
#define N 30

int main(void)
{
	static int8_t A[M * K], W[K * N];
	static int32_t C_tpu[M * N], C_cpu[M * N];
	struct tpu_run run;

	/* 1. open the TPU (/dev/tpu0) */
	tpu_t *t = tpu_open(NULL, 0);
	if (!t) {
		perror("tpu_open");
		return 1;
	}
	const struct tpu_info *info = tpu_get_info(t);
	printf("TPU has a %ux%u systolic array\n", info->rows, info->cols);

	/* 2. make some int8 data */
	srand(1);
	for (int i = 0; i < M * K; i++) A[i] = rand() % 256 - 128;
	for (int i = 0; i < K * N; i++) W[i] = rand() % 256 - 128;

	/* 3. C = A x W on the TPU ... */
	int err = tpu_matmul(t, A, W, C_tpu, M, K, N, &run);
	if (err) {
		printf("tpu_matmul failed: %s\n", tpu_strerror(err));
		return 1;
	}
	/* ... and on the CPU, to check */
	tpu_ref_matmul(A, W, C_cpu, M, K, N);

	printf("%dx%d @ %dx%d: %s\n", M, K, K, N,
	       memcmp(C_tpu, C_cpu, sizeof(C_tpu)) ? "MISMATCH" : "TPU result == CPU result");
	printf("TPU: %llu cycles, %llu MACs, %u instructions\n",
	       (unsigned long long)run.cycles, (unsigned long long)run.macs, run.instrs);
	printf("C[0][0..4] = %d %d %d %d %d\n", C_tpu[0], C_tpu[1], C_tpu[2], C_tpu[3], C_tpu[4]);
	tpu_close(t);
	return 0;
}
