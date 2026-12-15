/* The smallest TPU program: multiply two small int8 matrices on the TPU.
 *
 *   gcc -O2 -static -o hello_tpu hello_tpu.c ../lib/libtpu.c
 *   ./hello_tpu
 */
#include <stdio.h>
#include "../lib/libtpu.h"

int main(void)
{
	int8_t A[2][3] = { { 1, 2, 3 }, { 4, 5, 6 } };
	int8_t W[3][2] = { { 7, 8 }, { 9, 10 }, { 11, 12 } };
	int32_t C[2][2];
	struct tpu_run run;
	tpu_t *t = tpu_open(NULL, 0);

	if (!t) {
		perror("tpu_open");
		return 1;
	}
	int err = tpu_matmul(t, &A[0][0], &W[0][0], &C[0][0], 2, 3, 2, &run);
	if (err) {
		printf("tpu_matmul failed: %s\n", tpu_strerror(err));
		return 1;
	}
	printf("C = A x W computed on the TPU (%llu cycles):\n", (unsigned long long)run.cycles);
	for (int i = 0; i < 2; i++)
		printf("  [%4d %4d]\n", C[i][0], C[i][1]);
	tpu_close(t);
	return 0;
}
