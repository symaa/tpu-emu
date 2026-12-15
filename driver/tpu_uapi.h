/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
/*
 * User-space interface of the tpu driver (/dev/tpu0, /dev/tpu1, ...).
 *
 *   fd = open("/dev/tpu0", O_RDWR);
 *   ioctl(fd, TPU_IOC_INFO, &info);                 array size etc.
 *   buf = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
 *                                                   DMA buffer shared with the TPU
 *   ...put matrices into buf, build a program whose host addresses are
 *      OFFSETS into buf...
 *   ioctl(fd, TPU_IOC_RUN, &run);                   blocks until the job ends
 *
 * The driver copies the program, checks that every host access stays inside
 * this file's buffer, rewrites the offsets into bus addresses and starts the
 * device.  A program can never make the device touch memory it was not given.
 */
#ifndef TPU_UAPI_H
#define TPU_UAPI_H

#ifdef __KERNEL__
#include <linux/types.h>
#include <linux/ioctl.h>
#else
#include <stdint.h>
#include <sys/ioctl.h>
typedef uint32_t __u32;
typedef uint64_t __u64;
#endif

#define TPU_MAX_BUF        (4u << 20)   /* largest mmap per open file */
#define TPU_MAX_INSTRS     65536u       /* largest program */

struct tpu_info {
	__u32 rows;          /* systolic array R */
	__u32 cols;          /* systolic array C */
	__u32 ub_rows;       /* Unified Buffer rows (max(R, C) bytes each) */
	__u32 acc_rows;      /* accumulator rows (C x int32 each) */
	__u32 version;       /* device VERSION register */
	__u32 max_buf;       /* TPU_MAX_BUF */
};

/* tpu_run.error: 0 = success; 1..6 = device ERROR register; 100+ = driver */
enum tpu_error {
	TPU_OK = 0,
	TPU_ERR_NO_BACKEND = 1,
	TPU_ERR_BUSY = 2,
	TPU_ERR_BAD_PROGRAM = 3,
	TPU_ERR_DMA_FAULT = 4,
	TPU_ERR_BACKEND_LOST = 5,
	TPU_ERR_EMPTY_PROGRAM = 6,
	TPU_ERR_VERIFY = 100,        /* access outside the buffer, see bad_instr */
	TPU_ERR_NO_BUFFER = 101,     /* program touches memory but nothing is mmapped */
	TPU_ERR_TIMEOUT = 102,       /* device did not finish; it was reset */
};

struct tpu_run {
	/* in */
	__u64 prog;          /* user pointer to count * 32-byte instructions */
	__u32 count;
	__u32 timeout_ms;    /* 0 = 10 s */
	/* out */
	__u32 error;         /* enum tpu_error */
	__u32 bad_instr;     /* TPU_ERR_VERIFY: index of the rejected instruction */
	__u32 instrs;        /* instructions executed */
	__u32 pad;
	__u64 cycles;        /* modelled device cycles */
	__u64 macs;
	__u32 cyc[5];        /* dma_in, weights, matmul, activate, dma_out */
	__u32 pad2;
};

#define TPU_IOC_MAGIC  'T'
#define TPU_IOC_INFO   _IOR(TPU_IOC_MAGIC, 1, struct tpu_info)
#define TPU_IOC_RUN    _IOWR(TPU_IOC_MAGIC, 2, struct tpu_run)
#define TPU_IOC_RESET  _IO(TPU_IOC_MAGIC, 3)

#endif
