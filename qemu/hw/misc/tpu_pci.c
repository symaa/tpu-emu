/*
 * tpu-pci: a virtual TPU on the PCI bus (layer 4 of the tpu-emu project).
 *
 * The device owns what a real accelerator card owns on the bus: a BAR of
 * MMIO registers, bus-master DMA into guest RAM and an interrupt (MSI or
 * INTx).  The compute (the TPU core, layer 5) runs in a separate process,
 * reached through a chardev socket:
 *
 *   guest driver --MMIO--> tpu-pci --chardev--> python -m tpu.backend
 *                              ^                         |
 *                              +--- DMA_READ/DMA_WRITE --+  (served here with
 *                                                            pci_dma_read/write)
 *
 * Usage:
 *   python -m tpu.backend --socket /tmp/tpu.sock &
 *   qemu-system-x86_64 ... \
 *     -chardev socket,id=tpu0,path=/tmp/tpu.sock,reconnect-ms=1000 \
 *     -device tpu-pci,chardev=tpu0[,cycle-ns=1]
 *
 * Register map and protocol: docs/device.md in the tpu-emu repository.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/error-report.h"
#include "qemu/timer.h"
#include "qemu/module.h"
#include "qapi/error.h"
#include "hw/pci/pci.h"
#include "hw/pci/pci_device.h"
#include "hw/pci/msi.h"
#include "hw/core/qdev-properties.h"
#include "hw/core/qdev-properties-system.h"
#include "chardev/char-fe.h"
#include "qom/object.h"

#define TYPE_TPU_PCI "tpu-pci"
OBJECT_DECLARE_SIMPLE_TYPE(TpuPciState, TPU_PCI)

#define TPU_DEVICE_ID   0x7470          /* vendor 0x1234 (QEMU) */
#define TPU_MAGIC       0x54505531      /* "TPU1" */
#define TPU_VERSION     0x00010000      /* 1.0 */
#define TPU_PROTO       1
#define TPU_BAR_SIZE    0x1000

/* registers (32-bit) */
enum {
    REG_ID          = 0x00,
    REG_VERSION     = 0x04,
    REG_ARRAY_DIM   = 0x08,     /* rows | cols << 16, from the backend */
    REG_UB_ROWS     = 0x0c,
    REG_ACC_ROWS    = 0x10,
    REG_STATUS      = 0x14,
    REG_CTRL        = 0x18,
    REG_IRQ_STATUS  = 0x1c,
    REG_IRQ_ACK     = 0x20,     /* write 1 to clear */
    REG_IRQ_ENABLE  = 0x24,
    REG_PROG_LO     = 0x28,
    REG_PROG_HI     = 0x2c,
    REG_PROG_COUNT  = 0x30,
    REG_ERROR       = 0x34,
    REG_CYCLES_LO   = 0x38,
    REG_CYCLES_HI   = 0x3c,
    REG_MACS_LO     = 0x40,
    REG_MACS_HI     = 0x44,
    REG_JOBS_DONE   = 0x48,
    REG_INSTRS      = 0x4c,
    REG_CYC_CAT     = 0x50,     /* 5 x 32-bit: dma_in, weights, matmul, activate, dma_out */
    REG_SCRATCH     = 0x64,
};
#define N_CAT 5

#define STATUS_BUSY         (1u << 0)
#define STATUS_DONE         (1u << 1)
#define STATUS_ERROR        (1u << 2)
#define STATUS_READY        (1u << 3)   /* backend connected and said hello */

#define CTRL_START          (1u << 0)
#define CTRL_RESET          (1u << 1)

#define IRQ_DONE            (1u << 0)
#define IRQ_ERROR           (1u << 1)

enum {
    ERR_NONE = 0,
    ERR_NO_BACKEND = 1,
    ERR_BUSY = 2,
    ERR_BAD_PROGRAM = 3,    /* backend reported a device error */
    ERR_DMA_FAULT = 4,
    ERR_BACKEND_LOST = 5,
    ERR_EMPTY_PROGRAM = 6,
};

/* wire protocol (little-endian): u32 type, u32 len, payload */
enum {
    MSG_HELLO = 1, MSG_RUN = 2, MSG_DMA_READ = 3, MSG_DMA_DATA = 4,
    MSG_DMA_WRITE = 5, MSG_DMA_WRITE_ACK = 6, MSG_DONE = 7, MSG_RESET = 8,
};
enum { DONE_OK = 0, DONE_DEVICE_ERROR = 1, DONE_DMA_FAULT = 2, DONE_ABORTED = 3 };

#define MAX_CHUNK   (64 * 1024)
#define HDR_SIZE    8
#define RX_SIZE     (HDR_SIZE + 8 + MAX_CHUNK)

struct TpuPciState {
    PCIDevice pdev;
    MemoryRegion mmio;
    CharFrontend chr;
    QEMUTimer done_timer;

    /* properties */
    uint32_t cycle_ns;      /* >0: completion is delayed by cycles * cycle_ns (virtual time) */

    /* backend */
    bool connected;
    bool ready;
    uint32_t rows, cols, ub_rows, acc_rows;
    uint8_t rx[RX_SIZE];
    uint32_t rx_len;

    /* registers */
    uint32_t status;
    uint32_t irq_status;
    uint32_t irq_enable;
    uint64_t prog_addr;
    uint32_t prog_count;
    uint32_t error;
    uint64_t cycles, macs;
    uint32_t instrs;
    uint32_t cyc_cat[N_CAT];
    uint32_t jobs_done;
    uint32_t scratch;

    /* job */
    bool in_backend;        /* RUN sent, DONE not yet received */
    bool aborting;          /* reset sent while a job ran; drop its traffic */
    uint32_t pending_status;
};

/* ------------------------------------------------------------------ irq */

static void tpu_update_irq(TpuPciState *s)
{
    bool level = (s->irq_status & s->irq_enable) != 0;

    if (msi_enabled(&s->pdev)) {
        if (level) {
            msi_notify(&s->pdev, 0);
        }
    } else {
        pci_set_irq(&s->pdev, level);
    }
}

static void tpu_raise(TpuPciState *s, uint32_t bits)
{
    s->irq_status |= bits;
    tpu_update_irq(s);
}

/* ------------------------------------------------------------------ wire */

static void tpu_send(TpuPciState *s, uint32_t type, const void *a, uint32_t alen,
                     const void *b, uint32_t blen)
{
    uint8_t hdr[HDR_SIZE];

    stl_le_p(hdr, type);
    stl_le_p(hdr + 4, alen + blen);
    qemu_chr_fe_write_all(&s->chr, hdr, sizeof(hdr));
    if (alen) {
        qemu_chr_fe_write_all(&s->chr, a, alen);
    }
    if (blen) {
        qemu_chr_fe_write_all(&s->chr, b, blen);
    }
}

static void tpu_finish(TpuPciState *s, uint32_t err)
{
    s->status &= ~STATUS_BUSY;
    if (err) {
        s->error = err;
        s->status |= STATUS_ERROR;
        tpu_raise(s, IRQ_ERROR);
    } else {
        s->status |= STATUS_DONE;
        s->jobs_done++;
        tpu_raise(s, IRQ_DONE);
    }
}

static void tpu_done_timer(void *opaque)
{
    TpuPciState *s = opaque;

    tpu_finish(s, s->pending_status);
}

static void tpu_start(TpuPciState *s)
{
    uint8_t run[12];

    if (s->status & STATUS_BUSY) {
        s->error = ERR_BUSY;    /* the running job is not disturbed */
        s->status |= STATUS_ERROR;
        tpu_raise(s, IRQ_ERROR);
        return;
    }
    s->status &= ~(STATUS_DONE | STATUS_ERROR);
    s->error = ERR_NONE;
    s->cycles = s->macs = 0;
    s->instrs = 0;
    memset(s->cyc_cat, 0, sizeof(s->cyc_cat));

    if (!s->ready) {
        tpu_finish(s, ERR_NO_BACKEND);
        return;
    }
    if (!s->prog_count) {
        tpu_finish(s, ERR_EMPTY_PROGRAM);
        return;
    }
    s->status |= STATUS_BUSY;
    s->in_backend = true;
    stq_le_p(run, s->prog_addr);
    stl_le_p(run + 8, s->prog_count);
    tpu_send(s, MSG_RUN, run, sizeof(run), NULL, 0);
}

static void tpu_reset_state(TpuPciState *s, bool tell_backend)
{
    timer_del(&s->done_timer);
    if (s->in_backend && !s->aborting) {
        /* keep BUSY until the backend confirms, so no new job overlaps */
        s->aborting = true;
    }
    s->status &= s->aborting ? STATUS_BUSY : 0;
    s->status |= s->ready ? STATUS_READY : 0;
    s->irq_status = 0;
    s->error = ERR_NONE;
    s->cycles = s->macs = 0;
    s->instrs = 0;
    memset(s->cyc_cat, 0, sizeof(s->cyc_cat));
    tpu_update_irq(s);
    if (tell_backend && s->ready) {
        tpu_send(s, MSG_RESET, NULL, 0, NULL, 0);
    }
}

/* ------------------------------------------------------------------ messages */

static void tpu_handle_dma_read(TpuPciState *s, const uint8_t *p, uint32_t len)
{
    uint64_t addr;
    uint32_t n;
    uint8_t st[4];
    g_autofree uint8_t *buf = NULL;
    MemTxResult r;

    if (len < 12) {
        return;
    }
    addr = ldq_le_p(p);
    n = MIN(ldl_le_p(p + 8), MAX_CHUNK);
    buf = g_malloc0(n);
    r = pci_dma_read(&s->pdev, addr, buf, n);
    if (r != MEMTX_OK) {
        qemu_log_mask(LOG_GUEST_ERROR, "tpu-pci: DMA read 0x%" PRIx64 "+%u failed\n",
                      addr, n);
    }
    stl_le_p(st, r != MEMTX_OK);
    tpu_send(s, MSG_DMA_DATA, st, 4, buf, r == MEMTX_OK ? n : 0);
}

static void tpu_handle_dma_write(TpuPciState *s, const uint8_t *p, uint32_t len)
{
    uint64_t addr;
    uint8_t st[4];
    MemTxResult r;

    if (len < 8) {
        return;
    }
    addr = ldq_le_p(p);
    r = pci_dma_write(&s->pdev, addr, p + 8, len - 8);
    if (r != MEMTX_OK) {
        qemu_log_mask(LOG_GUEST_ERROR, "tpu-pci: DMA write 0x%" PRIx64 "+%u failed\n",
                      addr, len - 8);
    }
    stl_le_p(st, r != MEMTX_OK);
    tpu_send(s, MSG_DMA_WRITE_ACK, st, 4, NULL, 0);
}

static void tpu_handle_done(TpuPciState *s, const uint8_t *p, uint32_t len)
{
    uint32_t st;
    int i;

    if (len < 24 + 8 * N_CAT) {
        return;
    }
    st = ldl_le_p(p);
    s->in_backend = false;
    if (s->aborting) {
        s->aborting = false;
        s->status &= ~STATUS_BUSY;
        return;
    }
    if (!(s->status & STATUS_BUSY)) {
        return;
    }
    s->instrs = ldl_le_p(p + 4);
    s->cycles = ldq_le_p(p + 8);
    s->macs = ldq_le_p(p + 16);
    for (i = 0; i < N_CAT; i++) {
        s->cyc_cat[i] = (uint32_t)ldq_le_p(p + 24 + 8 * i);
    }
    if (len > 24 + 8 * N_CAT) {
        qemu_log_mask(LOG_GUEST_ERROR, "tpu-pci: job failed: %.*s\n",
                      (int)(len - 24 - 8 * N_CAT), (const char *)p + 24 + 8 * N_CAT);
    }
    s->pending_status = st == DONE_OK ? ERR_NONE
                      : st == DONE_DMA_FAULT ? ERR_DMA_FAULT : ERR_BAD_PROGRAM;
    if (s->cycle_ns && st == DONE_OK) {
        /* the device looks busy for as long as the modelled hardware would */
        timer_mod(&s->done_timer, qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) +
                  (int64_t)MIN(s->cycles * s->cycle_ns, (uint64_t)INT64_MAX / 2));
    } else {
        tpu_finish(s, s->pending_status);
    }
}

static void tpu_handle_msg(TpuPciState *s, uint32_t type, const uint8_t *p, uint32_t len)
{
    switch (type) {
    case MSG_HELLO:
        if (len >= 20 && ldl_le_p(p) == TPU_PROTO) {
            s->rows = ldl_le_p(p + 4);
            s->cols = ldl_le_p(p + 8);
            s->ub_rows = ldl_le_p(p + 12);
            s->acc_rows = ldl_le_p(p + 16);
            s->ready = true;
            s->status |= STATUS_READY;
        } else {
            qemu_log_mask(LOG_GUEST_ERROR, "tpu-pci: backend speaks another protocol\n");
        }
        break;
    case MSG_DMA_READ:
        if (!s->aborting) {
            tpu_handle_dma_read(s, p, len);
        }
        break;
    case MSG_DMA_WRITE:
        if (!s->aborting) {
            tpu_handle_dma_write(s, p, len);
        }
        break;
    case MSG_DONE:
        tpu_handle_done(s, p, len);
        break;
    default:
        qemu_log_mask(LOG_GUEST_ERROR, "tpu-pci: unknown message %u\n", type);
    }
}

static int tpu_can_receive(void *opaque)
{
    TpuPciState *s = opaque;

    return RX_SIZE - s->rx_len;
}

static void tpu_receive(void *opaque, const uint8_t *buf, int size)
{
    TpuPciState *s = opaque;

    assert(s->rx_len + size <= RX_SIZE);
    memcpy(s->rx + s->rx_len, buf, size);
    s->rx_len += size;

    while (s->rx_len >= HDR_SIZE) {
        uint32_t type = ldl_le_p(s->rx);
        uint32_t len = ldl_le_p(s->rx + 4);

        if (len > RX_SIZE - HDR_SIZE) {
            qemu_log_mask(LOG_GUEST_ERROR, "tpu-pci: oversized message, dropping link\n");
            s->rx_len = 0;
            qemu_chr_fe_disconnect(&s->chr);
            return;
        }
        if (s->rx_len < HDR_SIZE + len) {
            return;
        }
        tpu_handle_msg(s, type, s->rx + HDR_SIZE, len);
        memmove(s->rx, s->rx + HDR_SIZE + len, s->rx_len - HDR_SIZE - len);
        s->rx_len -= HDR_SIZE + len;
    }
}

static void tpu_event(void *opaque, QEMUChrEvent event)
{
    TpuPciState *s = opaque;

    switch (event) {
    case CHR_EVENT_OPENED:
        s->connected = true;
        s->rx_len = 0;
        break;
    case CHR_EVENT_CLOSED:
        s->connected = false;
        s->ready = false;
        s->rx_len = 0;
        s->status &= ~STATUS_READY;
        s->in_backend = false;
        if (s->aborting) {
            s->aborting = false;
            s->status &= ~STATUS_BUSY;
        } else if (s->status & STATUS_BUSY) {
            timer_del(&s->done_timer);
            tpu_finish(s, ERR_BACKEND_LOST);
        }
        break;
    default:
        break;
    }
}

/* ------------------------------------------------------------------ mmio */

static uint64_t tpu_mmio_read(void *opaque, hwaddr addr, unsigned size)
{
    TpuPciState *s = opaque;

    if (addr >= REG_CYC_CAT && addr < REG_CYC_CAT + 4 * N_CAT) {
        return s->cyc_cat[(addr - REG_CYC_CAT) / 4];
    }
    switch (addr) {
    case REG_ID:         return TPU_MAGIC;
    case REG_VERSION:    return TPU_VERSION;
    case REG_ARRAY_DIM:  return s->ready ? (s->rows | s->cols << 16) : 0;
    case REG_UB_ROWS:    return s->ready ? s->ub_rows : 0;
    case REG_ACC_ROWS:   return s->ready ? s->acc_rows : 0;
    case REG_STATUS:     return s->status;
    case REG_IRQ_STATUS: return s->irq_status;
    case REG_IRQ_ENABLE: return s->irq_enable;
    case REG_PROG_LO:    return (uint32_t)s->prog_addr;
    case REG_PROG_HI:    return s->prog_addr >> 32;
    case REG_PROG_COUNT: return s->prog_count;
    case REG_ERROR:      return s->error;
    case REG_CYCLES_LO:  return (uint32_t)s->cycles;
    case REG_CYCLES_HI:  return s->cycles >> 32;
    case REG_MACS_LO:    return (uint32_t)s->macs;
    case REG_MACS_HI:    return s->macs >> 32;
    case REG_JOBS_DONE:  return s->jobs_done;
    case REG_INSTRS:     return s->instrs;
    case REG_SCRATCH:    return s->scratch;
    default:
        qemu_log_mask(LOG_GUEST_ERROR, "tpu-pci: read of unknown register 0x%"
                      HWADDR_PRIx "\n", addr);
        return 0;
    }
}

static void tpu_mmio_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    TpuPciState *s = opaque;
    bool busy = s->status & STATUS_BUSY;

    switch (addr) {
    case REG_CTRL:
        if (val & CTRL_RESET) {
            tpu_reset_state(s, true);
        } else if (val & CTRL_START) {
            tpu_start(s);
        }
        break;
    case REG_IRQ_ACK:
        s->irq_status &= ~val;
        tpu_update_irq(s);
        break;
    case REG_IRQ_ENABLE:
        s->irq_enable = val & (IRQ_DONE | IRQ_ERROR);
        tpu_update_irq(s);
        break;
    case REG_PROG_LO:
        if (!busy) {
            s->prog_addr = deposit64(s->prog_addr, 0, 32, val);
        }
        break;
    case REG_PROG_HI:
        if (!busy) {
            s->prog_addr = deposit64(s->prog_addr, 32, 32, val);
        }
        break;
    case REG_PROG_COUNT:
        if (!busy) {
            s->prog_count = val;
        }
        break;
    case REG_SCRATCH:
        s->scratch = val;
        break;
    default:
        qemu_log_mask(LOG_GUEST_ERROR, "tpu-pci: write to read-only or unknown register 0x%"
                      HWADDR_PRIx "\n", addr);
    }
}

static const MemoryRegionOps tpu_mmio_ops = {
    .read = tpu_mmio_read,
    .write = tpu_mmio_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 4 },
    .impl = { .min_access_size = 4, .max_access_size = 4 },
};

/* ------------------------------------------------------------------ qom */

static void tpu_realize(PCIDevice *pdev, Error **errp)
{
    TpuPciState *s = TPU_PCI(pdev);

    pci_config_set_interrupt_pin(pdev->config, 1);
    if (msi_init(pdev, 0, 1, true, false, errp)) {
        return;
    }
    timer_init_ns(&s->done_timer, QEMU_CLOCK_VIRTUAL, tpu_done_timer, s);
    memory_region_init_io(&s->mmio, OBJECT(s), &tpu_mmio_ops, s, "tpu-mmio", TPU_BAR_SIZE);
    pci_register_bar(pdev, 0, PCI_BASE_ADDRESS_SPACE_MEMORY, &s->mmio);

    if (qemu_chr_fe_backend_connected(&s->chr)) {
        qemu_chr_fe_set_handlers(&s->chr, tpu_can_receive, tpu_receive, tpu_event,
                                 NULL, s, NULL, true);
    } else {
        warn_report("tpu-pci: no chardev given; every job will fail with NO_BACKEND");
    }
}

static void tpu_exit(PCIDevice *pdev)
{
    TpuPciState *s = TPU_PCI(pdev);

    timer_del(&s->done_timer);
    qemu_chr_fe_deinit(&s->chr, false);
    msi_uninit(pdev);
}

static void tpu_reset(DeviceState *dev)
{
    TpuPciState *s = TPU_PCI(dev);

    tpu_reset_state(s, true);
    s->irq_enable = 0;
    s->prog_addr = 0;
    s->prog_count = 0;
    s->jobs_done = 0;
    s->scratch = 0;
}

static const Property tpu_properties[] = {
    DEFINE_PROP_CHR("chardev", TpuPciState, chr),
    DEFINE_PROP_UINT32("cycle-ns", TpuPciState, cycle_ns, 0),
};

static void tpu_class_init(ObjectClass *klass, const void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);
    PCIDeviceClass *k = PCI_DEVICE_CLASS(klass);

    k->realize = tpu_realize;
    k->exit = tpu_exit;
    k->vendor_id = PCI_VENDOR_ID_QEMU;
    k->device_id = TPU_DEVICE_ID;
    k->revision = 0x01;
    k->class_id = PCI_CLASS_PROCESSOR_CO;
    dc->desc = "Virtual TPU (systolic-array accelerator, Python backend)";
    device_class_set_props(dc, tpu_properties);
    device_class_set_legacy_reset(dc, tpu_reset);
    set_bit(DEVICE_CATEGORY_MISC, dc->categories);
}

static const TypeInfo tpu_types[] = {
    {
        .name          = TYPE_TPU_PCI,
        .parent        = TYPE_PCI_DEVICE,
        .instance_size = sizeof(TpuPciState),
        .class_init    = tpu_class_init,
        .interfaces    = (const InterfaceInfo[]) {
            { INTERFACE_CONVENTIONAL_PCI_DEVICE },
            { },
        },
    },
};

DEFINE_TYPES(tpu_types)
