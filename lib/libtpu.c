/*
 * libtpu: see libtpu.h.  The tiling logic is a port of tpu/compiler.py;
 * tests/guest checks both produce the same results.
 */
#define _GNU_SOURCE
#include "libtpu.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

struct tpu {
	int fd;
	struct tpu_info info;
	uint8_t *buf;
	size_t size, used;
};

/* ---------------------------------------------------------------- program */

void tpu_prog_init(tpu_prog_t *p)
{
	memset(p, 0, sizeof(*p));
}

void tpu_prog_free(tpu_prog_t *p)
{
	free(p->code);
	memset(p, 0, sizeof(*p));
}

static void put32(uint8_t *b, uint32_t v)
{
	b[0] = v; b[1] = v >> 8; b[2] = v >> 16; b[3] = v >> 24;
}

int tpu_emit(tpu_prog_t *p, int op, int flags, int func, int shift,
	     uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4)
{
	uint8_t *ins;

	if (p->count == p->cap) {
		uint32_t cap = p->cap ? p->cap * 2 : 64;
		uint8_t *c = realloc(p->code, (size_t)cap * TPU_INSTR_SIZE);
		if (!c)
			return -1;
		p->code = c;
		p->cap = cap;
	}
	ins = p->code + (size_t)p->count++ * TPU_INSTR_SIZE;
	memset(ins, 0, TPU_INSTR_SIZE);
	ins[0] = op; ins[1] = flags; ins[2] = func; ins[3] = shift;
	put32(ins + 4, a0); put32(ins + 8, a1); put32(ins + 12, a2);
	put32(ins + 16, a3); put32(ins + 20, a4);
	return 0;
}

/* ---------------------------------------------------------------- device */

tpu_t *tpu_open(const char *path, size_t buf_size)
{
	tpu_t *t = calloc(1, sizeof(*t));
	long page = sysconf(_SC_PAGESIZE);

	if (!t)
		return NULL;
	if (!path)
		path = getenv("TPU_DEVICE") ? getenv("TPU_DEVICE") : "/dev/tpu0";
	if (!buf_size)
		buf_size = 1u << 20;
	buf_size = (buf_size + page - 1) / page * page;
	t->fd = open(path, O_RDWR | O_CLOEXEC);
	if (t->fd < 0)
		goto fail;
	if (ioctl(t->fd, TPU_IOC_INFO, &t->info) < 0)
		goto fail_fd;
	if (!t->info.rows) {
		errno = ENODEV;         /* card present, backend missing */
		goto fail_fd;
	}
	t->buf = mmap(NULL, buf_size, PROT_READ | PROT_WRITE, MAP_SHARED, t->fd, 0);
	if (t->buf == MAP_FAILED)
		goto fail_fd;
	t->size = buf_size;
	return t;

fail_fd:
	close(t->fd);
fail:
	free(t);
	return NULL;
}

void tpu_close(tpu_t *t)
{
	if (!t)
		return;
	munmap(t->buf, t->size);
	close(t->fd);
	free(t);
}

const struct tpu_info *tpu_get_info(const tpu_t *t)
{
	return &t->info;
}

void *tpu_alloc(tpu_t *t, size_t n)
{
	size_t off = (t->used + 63) & ~(size_t)63;

	if (off + n > t->size) {
		errno = ENOMEM;
		return NULL;
	}
	t->used = off + n;
	return t->buf + off;
}

uint32_t tpu_offset(const tpu_t *t, const void *p)
{
	return (uint32_t)((const uint8_t *)p - t->buf);
}

void tpu_free_all(tpu_t *t)
{
	t->used = 0;
}

int tpu_submit(tpu_t *t, const tpu_prog_t *p, struct tpu_run *run)
{
	struct tpu_run r = { .prog = (uintptr_t)p->code, .count = p->count };

	if (ioctl(t->fd, TPU_IOC_RUN, &r) < 0)
		return -1;
	if (run)
		*run = r;
	return r.error;
}

const char *tpu_strerror(int err)
{
	switch (err) {
	case TPU_OK:                return "ok";
	case TPU_ERR_NO_BACKEND:    return "no backend connected to the device";
	case TPU_ERR_BUSY:          return "device busy";
	case TPU_ERR_BAD_PROGRAM:   return "device rejected the program";
	case TPU_ERR_DMA_FAULT:     return "DMA fault";
	case TPU_ERR_BACKEND_LOST:  return "backend disconnected";
	case TPU_ERR_EMPTY_PROGRAM: return "empty program";
	case TPU_ERR_VERIFY:        return "program accesses memory outside its buffer";
	case TPU_ERR_NO_BUFFER:     return "no DMA buffer mapped";
	case TPU_ERR_TIMEOUT:       return "timeout (device was reset)";
	case -1:                    return strerror(errno);
	default:                    return "unknown error";
	}
}

/* ---------------------------------------------------------------- compiler */

typedef struct {
	int base, M, K, block;  /* UB rows [base + b*M, base + (b+1)*M) hold column block b */
} ub_matrix;

static int nblocks(int n, int size)
{
	return (n + size - 1) / size;
}

static int ub_end(const ub_matrix *x)
{
	return x->base + nblocks(x->K, x->block) * x->M;
}

static int min_i(int a, int b)
{
	return a < b ? a : b;
}

static ub_matrix load_matrix(tpu_prog_t *p, uint32_t host, int M, int K, int ub_base, int R)
{
	ub_matrix x = { ub_base, M, K, R };

	for (int b = 0, k0 = 0; k0 < K; b++, k0 += R)
		tpu_emit(p, TPU_READ_HOST_MEMORY, 0, 0, 0,
			 host + k0, ub_base + b * M, M, min_i(k0 + R, K) - k0, K);
	return x;
}

enum out_kind { OUT_UB, OUT_HOST_INT32 };

/* y = act(x @ W); returns 0 or -1 (EINVAL: does not fit) */
static int dense(tpu_prog_t *p, const struct tpu_info *info, const ub_matrix *x,
		 uint32_t w, int N, enum out_kind kind, uint32_t out, int relu, int shift,
		 ub_matrix *y)
{
	int R = info->rows, C = info->cols, M = x->M, K = x->K;
	int nk = nblocks(K, R), nn = nblocks(N, C);
	int per_group = nn * M <= (int)info->acc_rows ? nn : 1;

	if (x->block != R || M > (int)info->acc_rows) {
		errno = EINVAL;
		return -1;
	}
	for (int g0 = 0; g0 < nn; g0 += per_group) {
		int g1 = min_i(g0 + per_group, nn);

		for (int j = g0; j < g1; j++) {
			int n0 = j * C, n1 = min_i(n0 + C, N), acc = (j - g0) * M;

			for (int i = 0; i < nk; i++) {
				int k0 = i * R, k1 = min_i(k0 + R, K);
				tpu_emit(p, TPU_READ_WEIGHTS, 0, 0, 0, w + k0 * N + n0, k1 - k0, n1 - n0, N, 0);
				tpu_emit(p, TPU_MATMUL, i ? TPU_FLAG_ACCUMULATE : 0, 0, 0,
					 x->base + i * M, acc, M, 0, 0);
			}
		}
		for (int j = g0; j < g1; j++) {
			int n0 = j * C, n1 = min_i(n0 + C, N), acc = (j - g0) * M;

			if (kind == OUT_UB)
				tpu_emit(p, TPU_ACTIVATE, 0, relu ? TPU_FUNC_RELU : TPU_FUNC_NONE, shift,
					 acc, out + j * M, M, 0, 0);
			else
				tpu_emit(p, TPU_WRITE_HOST_MEMORY, TPU_FLAG_FROM_ACC, 0, 0,
					 acc, out + n0 * 4, M, n1 - n0, N * 4);
		}
	}
	if (y)
		*y = (ub_matrix){ (int)out, M, N, C };
	return 0;
}

static void store_matrix(tpu_prog_t *p, const ub_matrix *y, uint32_t host)
{
	for (int b = 0, n0 = 0; n0 < y->K; b++, n0 += y->block)
		tpu_emit(p, TPU_WRITE_HOST_MEMORY, 0, 0, 0,
			 y->base + b * y->M, host + n0, y->M, min_i(n0 + y->block, y->K) - n0, y->K);
}

static int fits_ub(const struct tpu_info *info, int rows)
{
	return rows <= (int)info->ub_rows;
}

int tpu_matmul(tpu_t *t, const int8_t *A, const int8_t *W, int32_t *C,
	       int M, int K, int N, struct tpu_run *run)
{
	const struct tpu_info *info = &t->info;
	tpu_prog_t p;
	int8_t *a, *w;
	int32_t *c;
	ub_matrix x;
	int ret = -1;

	if (M <= 0 || K <= 0 || N <= 0 || !fits_ub(info, nblocks(K, info->rows) * M)) {
		errno = EINVAL;
		return -1;
	}
	tpu_free_all(t);
	a = tpu_alloc(t, (size_t)M * K);
	w = tpu_alloc(t, (size_t)K * N);
	c = tpu_alloc(t, (size_t)M * N * 4);
	if (!a || !w || !c)
		return -1;
	memcpy(a, A, (size_t)M * K);
	memcpy(w, W, (size_t)K * N);

	tpu_prog_init(&p);
	x = load_matrix(&p, tpu_offset(t, a), M, K, 0, info->rows);
	if (dense(&p, info, &x, tpu_offset(t, w), N, OUT_HOST_INT32, tpu_offset(t, c), 0, 0, NULL))
		goto out;
	tpu_emit(&p, TPU_HALT, 0, 0, 0, 0, 0, 0, 0, 0);
	ret = tpu_submit(t, &p, run);
	if (ret == 0)
		memcpy(C, c, (size_t)M * N * 4);
out:
	tpu_prog_free(&p);
	return ret;
}

int tpu_mlp(tpu_t *t, const int8_t *X, int M, const tpu_layer_t *layers, int nlayers,
	    int8_t *Y, struct tpu_run *run)
{
	const struct tpu_info *info = &t->info;
	int C = info->cols, N_out;
	uint32_t *w_off;
	tpu_prog_t p;
	ub_matrix h;
	int8_t *x, *y;
	int ret = -1;

	if (info->rows != info->cols || nlayers <= 0 || M <= 0) {
		errno = EINVAL;
		return -1;
	}
	N_out = layers[nlayers - 1].N;
	tpu_free_all(t);
	x = tpu_alloc(t, (size_t)M * layers[0].K);
	w_off = calloc(nlayers, sizeof(*w_off));
	if (!x || !w_off)
		goto out_nofree;
	memcpy(x, X, (size_t)M * layers[0].K);
	for (int l = 0; l < nlayers; l++) {
		int8_t *w = tpu_alloc(t, (size_t)layers[l].K * layers[l].N);
		if (!w || (l && layers[l].K != layers[l - 1].N)) {
			errno = w ? EINVAL : ENOMEM;
			goto out_nofree;
		}
		memcpy(w, layers[l].W, (size_t)layers[l].K * layers[l].N);
		w_off[l] = tpu_offset(t, w);
	}
	y = tpu_alloc(t, (size_t)M * N_out);
	if (!y)
		goto out_nofree;

	tpu_prog_init(&p);
	h = load_matrix(&p, tpu_offset(t, x), M, layers[0].K, 0, info->rows);
	for (int l = 0; l < nlayers; l++) {
		/* ping-pong between two UB regions so a layer never overwrites its input */
		int out_base = h.base != 0 ? 0 : ub_end(&h);
		int need = nblocks(layers[l].N, C) * M;

		if (out_base == 0 && need > h.base)
			out_base = ub_end(&h);
		if (!fits_ub(info, ub_end(&h)) || !fits_ub(info, out_base + need)) {
			errno = EINVAL;
			goto out;
		}
		if (dense(&p, info, &h, w_off[l], layers[l].N, OUT_UB, out_base,
			  layers[l].relu, layers[l].shift, &h))
			goto out;
	}
	store_matrix(&p, &h, tpu_offset(t, y));
	tpu_emit(&p, TPU_HALT, 0, 0, 0, 0, 0, 0, 0, 0);
	ret = tpu_submit(t, &p, run);
	if (ret == 0)
		memcpy(Y, y, (size_t)M * N_out);
out:
	tpu_prog_free(&p);
out_nofree:
	free(w_off);
	return ret;
}

/* ---------------------------------------------------------------- reference */

int8_t tpu_requantize(int64_t v, int shift)
{
	if (shift > 0)
		v = (v + ((int64_t)1 << (shift - 1))) >> shift;
	return v < -128 ? -128 : v > 127 ? 127 : (int8_t)v;
}

void tpu_ref_matmul(const int8_t *A, const int8_t *W, int32_t *C, int M, int K, int N)
{
	for (int m = 0; m < M; m++)
		for (int n = 0; n < N; n++) {
			int64_t s = 0;
			for (int k = 0; k < K; k++)
				s += (int64_t)A[m * K + k] * W[k * N + n];
			C[m * N + n] = (int32_t)s;
		}
}

void tpu_ref_mlp(const int8_t *X, int M, const tpu_layer_t *layers, int nlayers, int8_t *Y)
{
	int maxw = layers[0].K;
	int8_t *h, *nh;

	for (int l = 0; l < nlayers; l++)
		if (layers[l].N > maxw)
			maxw = layers[l].N;
	h = malloc((size_t)M * maxw);
	nh = malloc((size_t)M * maxw);
	memcpy(h, X, (size_t)M * layers[0].K);
	for (int l = 0; l < nlayers; l++) {
		const tpu_layer_t *L = &layers[l];
		for (int m = 0; m < M; m++)
			for (int n = 0; n < L->N; n++) {
				int64_t s = 0;
				for (int k = 0; k < L->K; k++)
					s += (int64_t)h[m * L->K + k] * L->W[k * L->N + n];
				if (L->relu && s < 0)
					s = 0;
				nh[m * L->N + n] = tpu_requantize(s, L->shift);
			}
		int8_t *tmp = h; h = nh; nh = tmp;
	}
	memcpy(Y, h, (size_t)M * layers[nlayers - 1].N);
	free(h);
	free(nh);
}
