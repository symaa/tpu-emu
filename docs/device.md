# tpu-pci: the virtual TPU device (layer ④)

`tpu-pci` is a QEMU PCI device. Its source is `qemu/hw/misc/tpu_pci.c`, and `qemu/build.sh` adds it to QEMU. The device itself owns only what lives on the bus:

* registers (BAR0)
* DMA into guest RAM
* the interrupt

The computation runs in a separate Python process, `python -m tpu.backend`, which runs the layer ⑤ core.

```
guest driver ──MMIO──▶ tpu-pci (QEMU, C) ──chardev socket──▶ tpu.backend (Python) ──▶ TPUCore
                           ▲                                        │
                           └────── DMA_READ / DMA_WRITE ────────────┘
                                   (pci_dma_read / pci_dma_write on guest RAM)
```

Why split it this way: the device model stays small and idiomatic QEMU C, and the core has a single implementation that the unit tests, the visualization and the device all share. It works the same way as QEMU's vhost-user and vfio-user split. The cost is a socket round trip for each DMA. On the MNIST-sized MLP that is about 0.5 s.

## Running

```bash
qemu/build.sh                      # clones QEMU v11.1.4 into ./qemu-src and builds qemu-system-x86_64
python -m tpu.backend --socket /tmp/tpu.sock --size 16 &
qemu-src/build/qemu-system-x86_64 ... \
    -chardev socket,id=tpu0,path=/tmp/tpu.sock,reconnect-ms=1000 \
    -device tpu-pci,chardev=tpu0[,cycle-ns=1]
```

To test without a guest, run `python -m tpu.qtest [--mnist-size]`. It uses QEMU's qtest protocol to do what the driver will do. `pytest tests/test_qemu_device.py` covers the same path; it is skipped unless `TPU_QEMU` is set or `./qemu-src` has been built.

## PCI identity

| Field | Value |
|---|---|
| Vendor / device | `0x1234` / `0x7470` |
| Class | `0x0b40`, co-processor |
| BAR0 | 4 KiB of MMIO, 32-bit access only |
| Interrupt | MSI (1 vector) when the driver enables it, otherwise INTx pin A |

Vendor `0x1234` belongs to QEMU. Using it is fine for a course project but not for anything shipped.

## Registers (BAR0)

| Offset | Name | Access | Meaning |
|---|---|---|---|
| 0x00 | ID | RO | `0x54505531` ("TPU1") |
| 0x04 | VERSION | RO | `0x00010000` |
| 0x08 | ARRAY_DIM | RO | `rows \| cols << 16`. It reads 0 until the backend has said hello |
| 0x0C | UB_ROWS | RO | Unified Buffer rows. Each row is `max(rows, cols)` bytes |
| 0x10 | ACC_ROWS | RO | Accumulator rows. Each row is `cols` × int32 |
| 0x14 | STATUS | RO | bit 0 BUSY, bit 1 DONE, bit 2 ERROR, bit 3 READY (backend connected) |
| 0x18 | CTRL | WO | bit 0 START, bit 1 RESET (RESET wins if both are set) |
| 0x1C | IRQ_STATUS | RO | bit 0 DONE, bit 1 ERROR. Latched even while masked |
| 0x20 | IRQ_ACK | W1C | Clears IRQ_STATUS bits |
| 0x24 | IRQ_ENABLE | RW | Mask. The line is asserted while `IRQ_STATUS & IRQ_ENABLE` |
| 0x28 / 0x2C | PROG_LO / PROG_HI | RW | Guest-physical address of the program. Writes are ignored while BUSY |
| 0x30 | PROG_COUNT | RW | Number of 32-byte instructions |
| 0x34 | ERROR | RO | Last error code (see below) |
| 0x38 / 0x3C | CYCLES | RO | Modelled cycles of the last job (64-bit) |
| 0x40 / 0x44 | MACS | RO | MACs of the last job (64-bit) |
| 0x48 | JOBS_DONE | RO | Count of successful jobs since reset |
| 0x4C | INSTRS | RO | Instructions executed by the last job |
| 0x50–0x60 | CYC_DMA_IN, CYC_WEIGHTS, CYC_MATMUL, CYC_ACTIVATE, CYC_DMA_OUT | RO | Cycle breakdown of the last job |
| 0x64 | SCRATCH | RW | Free register, for probing the driver |

### Error codes

| Code | Name | Cause |
|---|---|---|
| 0 | NONE | |
| 1 | NO_BACKEND | START while no backend is connected |
| 2 | BUSY | START while a job is running. The running job is not disturbed |
| 3 | BAD_PROGRAM | The core rejected the program: unknown opcode, rows out of range, FIFO misuse, and so on |
| 4 | DMA_FAULT | A program or data address does not decode to guest RAM |
| 5 | BACKEND_LOST | The socket closed mid-job |
| 6 | EMPTY_PROGRAM | PROG_COUNT is 0 |

## Driver sequence

1. Check ID. Read ARRAY_DIM, UB_ROWS and ACC_ROWS to size tiles.
2. Write the program and data into DMA-able memory. Instruction addresses are 32-bit in this ISA, so data must sit below 4 GiB.
3. Write PROG_LO, PROG_HI and PROG_COUNT. Set IRQ_ENABLE. Write CTRL = START.
4. Wait for the interrupt (or poll until STATUS.BUSY clears). Read IRQ_STATUS and write the same value to IRQ_ACK.
5. On DONE, read the results from memory. On ERROR, read ERROR.

The core's state (UB, accumulators, weight FIFO) survives between jobs. CTRL = RESET, or a machine reset, clears it. If RESET arrives while the backend is still running a job, the device keeps BUSY set until the backend confirms the abort. Any DMA the aborted job still attempts is dropped.

### Timing (`cycle-ns`)

By default a job completes as soon as the backend finishes. With `cycle-ns=N`, the device stays BUSY for `cycles × N` ns of *virtual* time after the backend reports its result. The guest then sees the latency the modelled hardware would have. For example, `cycle-ns=1` models a 1 GHz TPU.

## Socket protocol

Each message is `u32 type, u32 payload_len, payload`, all little-endian. Every DMA payload is at most 64 KiB.

| Type | Direction | Payload |
|---|---|---|
| 1 HELLO | backend → device | `u32 version(1), rows, cols, ub_rows, acc_rows` |
| 2 RUN | device → backend | `u64 prog_addr, u32 count` |
| 3 DMA_READ | backend → device | `u64 addr, u32 len` |
| 4 DMA_DATA | device → backend | `u32 status (0 = ok)`, then data if ok |
| 5 DMA_WRITE | backend → device | `u64 addr`, then data |
| 6 DMA_WRITE_ACK | device → backend | `u32 status` |
| 7 DONE | backend → device | `u32 status (0 ok, 1 device error, 2 DMA fault, 3 aborted), u32 instrs, u64 cycles, u64 macs, u64 × 5 category cycles`, then an optional error text |
| 8 RESET | device → backend | none |

DMA requests are synchronous: the backend waits for each answer. While it waits it can also receive RESET. It then aborts the job and replies DONE(aborted).
