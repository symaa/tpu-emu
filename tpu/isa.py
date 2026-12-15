"""TPU instruction set (modelled on TPU v1's CISC instructions).

Every instruction is 32 bytes, little-endian, so a program can sit in host
(guest) memory and be fetched by the device over DMA -- this is the format the
QEMU device and the kernel driver will pass around later.

    byte 0      opcode
    byte 1      flags
    byte 2      func     (Activate: activation function)
    byte 3      shift    (Activate: right shift for int8 requantization)
    bytes 4-27  six uint32 operands a0..a5
    bytes 28-31 reserved (0)

Instructions (operands in order):

    READ_HOST_MEMORY   host_addr, ub_row, rows, cols, stride
        Copy a rows x cols int8 block from host memory (row pitch ``stride``
        bytes) into Unified Buffer rows ub_row..ub_row+rows-1, zero-padded to
        the UB width.
    READ_WEIGHTS       host_addr, rows, cols, stride
        Read a rows x cols int8 weight block (rows <= R, cols <= C) and push it,
        zero-padded to R x C, onto the Weight FIFO.
    MATMUL             ub_row, acc_row, rows            flags: ACCUMULATE
        Pop a weight tile from the FIFO, multiply UB rows ub_row.. (each R wide)
        by it, and write (or add, with ACCUMULATE) the rows x C int32 result
        into accumulator rows acc_row..
    ACTIVATE           acc_row, ub_row, rows            func, shift
        Apply func (NONE / RELU) to accumulator rows, requantize to int8
        (arithmetic right shift by ``shift``, round to nearest, clamp to
        [-128, 127]) and write them into UB rows ub_row.. (C wide).
    WRITE_HOST_MEMORY  src_row, host_addr, rows, cols, stride   flags: FROM_ACC
        Copy rows x cols values to host memory.  From the UB as int8, or with
        FROM_ACC from the accumulators as little-endian int32.
    SYNC               (no operands)  wait until earlier instructions finish
    HALT               (no operands)  end of program
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterable, List

INSTR_SIZE = 32
_FMT = "<BBBB6I4x"
assert struct.calcsize(_FMT) == INSTR_SIZE


class Op(IntEnum):
    HALT = 0x00
    READ_HOST_MEMORY = 0x01
    READ_WEIGHTS = 0x02
    MATMUL = 0x03
    ACTIVATE = 0x04
    WRITE_HOST_MEMORY = 0x05
    SYNC = 0x06


class Flag:
    ACCUMULATE = 0x01   # MATMUL: add into the accumulators instead of overwriting
    FROM_ACC = 0x02     # WRITE_HOST_MEMORY: read int32 accumulators instead of the UB


class Func(IntEnum):
    NONE = 0
    RELU = 1


# operand names per opcode, for the assembler/disassembler and error messages
OPERANDS = {
    Op.READ_HOST_MEMORY: ("host_addr", "ub_row", "rows", "cols", "stride"),
    Op.READ_WEIGHTS: ("host_addr", "rows", "cols", "stride"),
    Op.MATMUL: ("ub_row", "acc_row", "rows"),
    Op.ACTIVATE: ("acc_row", "ub_row", "rows"),
    Op.WRITE_HOST_MEMORY: ("src_row", "host_addr", "rows", "cols", "stride"),
    Op.SYNC: (),
    Op.HALT: (),
}


@dataclass
class Instr:
    op: Op
    args: List[int] = field(default_factory=list)
    flags: int = 0
    func: int = 0
    shift: int = 0

    def __post_init__(self):
        self.op = Op(self.op)
        n = len(OPERANDS[self.op])
        if len(self.args) != n:
            raise ValueError(f"{self.op.name} takes {n} operands {OPERANDS[self.op]}, got {len(self.args)}")

    def arg(self, name: str) -> int:
        return self.args[OPERANDS[self.op].index(name)]

    def encode(self) -> bytes:
        a = list(self.args) + [0] * (6 - len(self.args))
        return struct.pack(_FMT, int(self.op), self.flags, self.func, self.shift, *a)

    @classmethod
    def decode(cls, data: bytes) -> "Instr":
        op, flags, func, shift, *a = struct.unpack(_FMT, bytes(data[:INSTR_SIZE]))
        try:
            op = Op(op)
        except ValueError:
            raise ValueError(f"unknown opcode 0x{op:02x}") from None
        return cls(op, list(a[:len(OPERANDS[op])]), flags, func, shift)

    def __str__(self) -> str:
        parts = [f"{n}={v}" for n, v in zip(OPERANDS[self.op], self.args)]
        if self.flags & Flag.ACCUMULATE and self.op == Op.MATMUL:
            parts.append("ACCUMULATE")
        if self.flags & Flag.FROM_ACC and self.op == Op.WRITE_HOST_MEMORY:
            parts.append("FROM_ACC")
        if self.op == Op.ACTIVATE:
            parts.append(f"func={Func(self.func).name} shift={self.shift}")
        return f"{self.op.name:<18} " + " ".join(parts)


def assemble(instrs: Iterable[Instr]) -> bytes:
    return b"".join(i.encode() for i in instrs)


def disassemble(code: bytes) -> List[Instr]:
    if len(code) % INSTR_SIZE:
        raise ValueError("program length is not a multiple of 32 bytes")
    return [Instr.decode(code[i:i + INSTR_SIZE]) for i in range(0, len(code), INSTR_SIZE)]
