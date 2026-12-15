// SPDX-License-Identifier: GPL-2.0
/*
 * tpu: Linux driver for the tpu-pci virtual TPU (layer 3 of tpu-emu).
 *
 *   - PCI probe: BAR0 registers, 32-bit bus-master DMA, MSI (or INTx)
 *   - one misc device per card: /dev/tpu0, /dev/tpu1, ...
 *   - mmap: a DMA-coherent buffer per open file, shared with user space
 *   - TPU_IOC_RUN: copy the program in, verify and relocate its host
 *     addresses (offsets into the caller's buffer -> bus addresses), start
 *     the device and sleep until its interrupt
 *
 * Register map: docs/device.md.  User interface: tpu_uapi.h.
 */

#include <linux/module.h>
#include <linux/pci.h>
#include <linux/interrupt.h>
#include <linux/miscdevice.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/mm.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/wait.h>
#include <linux/mutex.h>
#include <linux/idr.h>
#include <linux/delay.h>

#include "tpu_uapi.h"

#define DRV_NAME "tpu"

#define TPU_VENDOR 0x1234
#define TPU_DEVICE 0x7470
#define TPU_MAGIC  0x54505531

/* registers */
#define REG_ID          0x00
#define REG_VERSION     0x04
#define REG_ARRAY_DIM   0x08
#define REG_UB_ROWS     0x0c
#define REG_ACC_ROWS    0x10
#define REG_STATUS      0x14
#define REG_CTRL        0x18
#define REG_IRQ_STATUS  0x1c
#define REG_IRQ_ACK     0x20
#define REG_IRQ_ENABLE  0x24
#define REG_PROG_LO     0x28
#define REG_PROG_HI     0x2c
#define REG_PROG_COUNT  0x30
#define REG_ERROR       0x34
#define REG_CYCLES_LO   0x38
#define REG_CYCLES_HI   0x3c
#define REG_MACS_LO     0x40
#define REG_MACS_HI     0x44
#define REG_INSTRS      0x4c
#define REG_CYC_CAT     0x50

#define STATUS_BUSY     BIT(0)
#define STATUS_READY    BIT(3)
#define CTRL_START      BIT(0)
#define CTRL_RESET      BIT(1)
#define IRQ_DONE        BIT(0)
#define IRQ_ERROR       BIT(1)

/* ISA (tpu/isa.py): 32 bytes, op flags func shift, 6 x u32 args, 4 reserved */
#define INSTR_SIZE      32
#define OP_READ_HOST_MEMORY  0x01
#define OP_READ_WEIGHTS      0x02
#define OP_WRITE_HOST_MEMORY 0x05
#define FLAG_FROM_ACC        0x02

struct tpu_dev {
	struct pci_dev *pdev;
	void __iomem *regs;
	struct miscdevice misc;
	char name[16];
	int id;
	struct tpu_info info;

	struct mutex lock;          /* one job at a time */
	wait_queue_head_t wq;
	u32 irq_status;             /* latched by the interrupt handler */
	bool irq_seen;
	unsigned long jobs, irqs;
};

struct tpu_file {
	struct tpu_dev *tpu;
	struct mutex lock;
	void *buf;                  /* DMA-coherent, mapped into the caller */
	dma_addr_t buf_dma;
	size_t buf_size;
};

static DEFINE_IDA(tpu_ida);

static inline u32 tpu_rd(struct tpu_dev *t, u32 reg)
{
	return ioread32(t->regs + reg);
}

static inline void tpu_wr(struct tpu_dev *t, u32 reg, u32 val)
{
	iowrite32(val, t->regs + reg);
}

/* ------------------------------------------------------------- interrupt */

static irqreturn_t tpu_irq(int irq, void *data)
{
	struct tpu_dev *t = data;
	u32 st = tpu_rd(t, REG_IRQ_STATUS);

	if (!st)
		return IRQ_NONE;        /* INTx may be shared */
	tpu_wr(t, REG_IRQ_ACK, st);
	t->irq_status |= st;
	t->irqs++;
	smp_wmb();
	WRITE_ONCE(t->irq_seen, true);
	wake_up(&t->wq);
	return IRQ_HANDLED;
}

/* ------------------------------------------------------------- verify */

/*
 * Check every host access of the program against [0, buf_size) and turn the
 * offsets into bus addresses.  Returns the index of the first bad
 * instruction, or -1.
 */
static long tpu_verify_relocate(u8 *prog, u32 count, struct tpu_file *tf, u32 *error)
{
	u32 i;

	for (i = 0; i < count; i++) {
		u8 *ins = prog + (size_t)i * INSTR_SIZE;
		u8 op = ins[0], flags = ins[1];
		__le32 *a = (__le32 *)(ins + 4);
		int addr_arg, rows_arg;
		u32 rows, cols, stride, elem = 1;
		u64 off, span;

		switch (op) {
		case OP_READ_HOST_MEMORY:
			addr_arg = 0; rows_arg = 2;     /* addr, ub_row, rows, cols, stride */
			break;
		case OP_READ_WEIGHTS:
			addr_arg = 0; rows_arg = 1;     /* addr, rows, cols, stride */
			break;
		case OP_WRITE_HOST_MEMORY:
			addr_arg = 1; rows_arg = 2;     /* src, addr, rows, cols, stride */
			if (flags & FLAG_FROM_ACC)
				elem = 4;
			break;
		default:
			continue;               /* no host access; the device checks the rest */
		}
		if (!tf->buf) {
			*error = TPU_ERR_NO_BUFFER;
			return i;
		}
		off = le32_to_cpu(a[addr_arg]);
		rows = le32_to_cpu(a[rows_arg]);
		cols = le32_to_cpu(a[rows_arg + 1]);
		stride = le32_to_cpu(a[rows_arg + 2]);
		if (rows && cols) {
			span = (u64)(rows - 1) * stride + (u64)cols * elem;
			if (off + span > tf->buf_size) {
				*error = TPU_ERR_VERIFY;
				return i;
			}
		} else if (off > tf->buf_size) {
			*error = TPU_ERR_VERIFY;
			return i;
		}
		a[addr_arg] = cpu_to_le32((u32)(tf->buf_dma + off));
	}
	return -1;
}

/* ------------------------------------------------------------- jobs */

static long tpu_run(struct tpu_file *tf, struct tpu_run __user *uarg)
{
	struct tpu_dev *t = tf->tpu;
	struct device *dev = &t->pdev->dev;
	struct tpu_run r;
	dma_addr_t prog_dma;
	size_t prog_size;
	u8 *prog;
	long bad, left;
	int i, ret = 0;

	if (copy_from_user(&r, uarg, sizeof(r)))
		return -EFAULT;
	if (!r.count || r.count > TPU_MAX_INSTRS)
		return -EINVAL;
	r.error = r.bad_instr = r.instrs = r.pad = r.pad2 = 0;
	r.cycles = r.macs = 0;
	memset(r.cyc, 0, sizeof(r.cyc));

	/* The program goes into a kernel buffer, so user space cannot change it
	 * after it has been checked. */
	prog_size = (size_t)r.count * INSTR_SIZE;
	prog = dma_alloc_coherent(dev, prog_size, &prog_dma, GFP_KERNEL);
	if (!prog)
		return -ENOMEM;
	if (copy_from_user(prog, u64_to_user_ptr(r.prog), prog_size)) {
		ret = -EFAULT;
		goto out_free;
	}

	mutex_lock(&tf->lock);          /* the buffer cannot be replaced mid-job */
	bad = tpu_verify_relocate(prog, r.count, tf, &r.error);
	if (bad >= 0) {
		r.bad_instr = bad;
		goto out_copy;
	}

	mutex_lock(&t->lock);
	t->irq_status = 0;
	WRITE_ONCE(t->irq_seen, false);
	tpu_wr(t, REG_PROG_LO, lower_32_bits(prog_dma));
	tpu_wr(t, REG_PROG_HI, upper_32_bits(prog_dma));
	tpu_wr(t, REG_PROG_COUNT, r.count);
	tpu_wr(t, REG_CTRL, CTRL_START);

	left = wait_event_timeout(t->wq, READ_ONCE(t->irq_seen),
				  msecs_to_jiffies(r.timeout_ms ? r.timeout_ms : 10000));
	if (!left) {
		/* stop the job before its buffers go away */
		tpu_wr(t, REG_CTRL, CTRL_RESET);
		for (i = 0; i < 1000 && (tpu_rd(t, REG_STATUS) & STATUS_BUSY); i++)
			msleep(5);
		dev_warn(dev, "job timed out; device reset\n");
		r.error = TPU_ERR_TIMEOUT;
	} else {
		smp_rmb();
		r.error = (t->irq_status & IRQ_ERROR) ? tpu_rd(t, REG_ERROR) : TPU_OK;
		r.instrs = tpu_rd(t, REG_INSTRS);
		r.cycles = tpu_rd(t, REG_CYCLES_LO) | (u64)tpu_rd(t, REG_CYCLES_HI) << 32;
		r.macs = tpu_rd(t, REG_MACS_LO) | (u64)tpu_rd(t, REG_MACS_HI) << 32;
		for (i = 0; i < 5; i++)
			r.cyc[i] = tpu_rd(t, REG_CYC_CAT + 4 * i);
		if (!r.error)
			t->jobs++;
	}
	mutex_unlock(&t->lock);

out_copy:
	mutex_unlock(&tf->lock);
	if (copy_to_user(uarg, &r, sizeof(r)))
		ret = -EFAULT;
out_free:
	dma_free_coherent(dev, prog_size, prog, prog_dma);
	return ret;
}

/* ------------------------------------------------------------- file ops */

static int tpu_open(struct inode *inode, struct file *f)
{
	struct tpu_dev *t = container_of(f->private_data, struct tpu_dev, misc);
	struct tpu_file *tf = kzalloc(sizeof(*tf), GFP_KERNEL);

	if (!tf)
		return -ENOMEM;
	tf->tpu = t;
	mutex_init(&tf->lock);
	f->private_data = tf;
	get_device(&t->pdev->dev);
	return 0;
}

static int tpu_release(struct inode *inode, struct file *f)
{
	struct tpu_file *tf = f->private_data;
	struct device *dev = &tf->tpu->pdev->dev;

	if (tf->buf)
		dma_free_coherent(dev, tf->buf_size, tf->buf, tf->buf_dma);
	put_device(dev);
	kfree(tf);
	return 0;
}

static int tpu_mmap(struct file *f, struct vm_area_struct *vma)
{
	struct tpu_file *tf = f->private_data;
	struct device *dev = &tf->tpu->pdev->dev;
	size_t size = vma->vm_end - vma->vm_start;
	int ret;

	if (vma->vm_pgoff || size > TPU_MAX_BUF)
		return -EINVAL;
	mutex_lock(&tf->lock);
	if (tf->buf && size != tf->buf_size) {
		ret = -EBUSY;           /* one buffer per open file */
		goto out;
	}
	if (!tf->buf) {
		tf->buf = dma_alloc_coherent(dev, size, &tf->buf_dma, GFP_KERNEL);
		if (!tf->buf) {
			ret = -ENOMEM;
			goto out;
		}
		tf->buf_size = size;
	}
	/* The buffer lives until the file is closed, which happens only after
	 * every mapping is gone (the mapping holds a reference to the file). */
	ret = dma_mmap_coherent(dev, vma, tf->buf, tf->buf_dma, size);
out:
	mutex_unlock(&tf->lock);
	return ret;
}

static long tpu_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	struct tpu_file *tf = f->private_data;
	struct tpu_dev *t = tf->tpu;

	switch (cmd) {
	case TPU_IOC_INFO:
		return copy_to_user((void __user *)arg, &t->info, sizeof(t->info)) ? -EFAULT : 0;
	case TPU_IOC_RUN:
		return tpu_run(tf, (struct tpu_run __user *)arg);
	case TPU_IOC_RESET:
		mutex_lock(&t->lock);
		tpu_wr(t, REG_CTRL, CTRL_RESET);
		tpu_wr(t, REG_IRQ_ENABLE, IRQ_DONE | IRQ_ERROR);
		mutex_unlock(&t->lock);
		return 0;
	default:
		return -ENOTTY;
	}
}

static const struct file_operations tpu_fops = {
	.owner          = THIS_MODULE,
	.open           = tpu_open,
	.release        = tpu_release,
	.mmap           = tpu_mmap,
	.unlocked_ioctl = tpu_ioctl,
	.compat_ioctl   = compat_ptr_ioctl,
};

/* ------------------------------------------------------------- sysfs */

static ssize_t stats_show(struct device *d, struct device_attribute *attr, char *buf)
{
	/* misc_register() sets the class device's drvdata to the miscdevice */
	struct miscdevice *m = dev_get_drvdata(d);
	struct tpu_dev *t = container_of(m, struct tpu_dev, misc);

	return sysfs_emit(buf, "array %ux%u, jobs %lu, interrupts %lu, backend %s\n",
			  t->info.rows, t->info.cols, t->jobs, t->irqs,
			  tpu_rd(t, REG_STATUS) & STATUS_READY ? "connected" : "missing");
}
static DEVICE_ATTR_RO(stats);

static struct attribute *tpu_attrs[] = { &dev_attr_stats.attr, NULL };
ATTRIBUTE_GROUPS(tpu);

/* ------------------------------------------------------------- pci */

static int tpu_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
	struct tpu_dev *t;
	u32 dim;
	int ret, i;

	t = devm_kzalloc(&pdev->dev, sizeof(*t), GFP_KERNEL);
	if (!t)
		return -ENOMEM;
	t->pdev = pdev;
	mutex_init(&t->lock);
	init_waitqueue_head(&t->wq);

	ret = pcim_enable_device(pdev);
	if (ret)
		return ret;
	ret = pcim_iomap_regions(pdev, BIT(0), DRV_NAME);
	if (ret)
		return ret;
	t->regs = pcim_iomap_table(pdev)[0];
	if (tpu_rd(t, REG_ID) != TPU_MAGIC) {
		dev_err(&pdev->dev, "unexpected ID 0x%08x\n", tpu_rd(t, REG_ID));
		return -ENODEV;
	}
	pci_set_master(pdev);
	/* the ISA carries 32-bit host addresses */
	ret = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(32));
	if (ret)
		return ret;

	ret = pci_alloc_irq_vectors(pdev, 1, 1, PCI_IRQ_MSI | PCI_IRQ_INTX);
	if (ret < 0)
		return ret;
	ret = devm_request_irq(&pdev->dev, pci_irq_vector(pdev, 0), tpu_irq,
			       IRQF_SHARED, DRV_NAME, t);
	if (ret)
		goto err_vec;

	tpu_wr(t, REG_CTRL, CTRL_RESET);
	tpu_wr(t, REG_IRQ_ENABLE, IRQ_DONE | IRQ_ERROR);

	/* the backend says hello right after QEMU connects; give it a moment */
	for (i = 0; i < 100 && !(tpu_rd(t, REG_STATUS) & STATUS_READY); i++)
		msleep(10);
	dim = tpu_rd(t, REG_ARRAY_DIM);
	t->info = (struct tpu_info) {
		.rows = dim & 0xffff, .cols = dim >> 16,
		.ub_rows = tpu_rd(t, REG_UB_ROWS), .acc_rows = tpu_rd(t, REG_ACC_ROWS),
		.version = tpu_rd(t, REG_VERSION), .max_buf = TPU_MAX_BUF,
	};

	t->id = ida_alloc(&tpu_ida, GFP_KERNEL);
	if (t->id < 0) {
		ret = t->id;
		goto err_vec;
	}
	snprintf(t->name, sizeof(t->name), "tpu%d", t->id);
	t->misc = (struct miscdevice) {
		.minor = MISC_DYNAMIC_MINOR, .name = t->name, .fops = &tpu_fops,
		.parent = &pdev->dev, .groups = tpu_groups, .mode = 0666,
	};
	pci_set_drvdata(pdev, t);
	ret = misc_register(&t->misc);
	if (ret)
		goto err_ida;

	dev_info(&pdev->dev, "%s: %ux%u systolic array, UB %u rows, %u accumulators, %s, backend %s\n",
		 t->name, t->info.rows, t->info.cols, t->info.ub_rows, t->info.acc_rows,
		 pdev->msi_enabled ? "MSI" : "INTx",
		 t->info.rows ? "connected" : "missing");
	return 0;

err_ida:
	ida_free(&tpu_ida, t->id);
err_vec:
	pci_free_irq_vectors(pdev);
	return ret;
}

static void tpu_remove(struct pci_dev *pdev)
{
	struct tpu_dev *t = pci_get_drvdata(pdev);

	misc_deregister(&t->misc);
	tpu_wr(t, REG_IRQ_ENABLE, 0);
	tpu_wr(t, REG_CTRL, CTRL_RESET);
	devm_free_irq(&pdev->dev, pci_irq_vector(pdev, 0), t);
	pci_free_irq_vectors(pdev);
	ida_free(&tpu_ida, t->id);
}

static const struct pci_device_id tpu_ids[] = {
	{ PCI_DEVICE(TPU_VENDOR, TPU_DEVICE) },
	{ }
};
MODULE_DEVICE_TABLE(pci, tpu_ids);

static struct pci_driver tpu_driver = {
	.name     = DRV_NAME,
	.id_table = tpu_ids,
	.probe    = tpu_probe,
	.remove   = tpu_remove,
};
module_pci_driver(tpu_driver);

MODULE_DESCRIPTION("Driver for the tpu-pci virtual TPU (tpu-emu course project)");
MODULE_LICENSE("GPL");
