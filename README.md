# TPU Emulation

目標架構（由上而下）：

```
① 應用程式（Guest VM）  tpu_matmul / MNIST 推論      ← C 範例已完成
② 使用者端函式庫         矩陣運算 → TPU 指令          ← 已完成（libtpu，C）
③ Linux kernel driver    PCI、DMA、暫存器、中斷        ← 已完成
══════ VM 邊界 ══════
④ QEMU 虛擬 PCI 裝置     MMIO、DMA、中斷           ← 已完成
⑤ TPU 運算核心模型                                ← 已完成
```

目前內容：

1. **`systolic/`**：cycle-accurate、weight-stationary（與 TPU v1 相同）的 systolic array，以及切 tile 的排程器。
2. **`viz/index.html`**：瀏覽器視覺化，逐拍播放資料在陣列中的流動，適合上課 demo。
3. **`tpu/`**：完整的 TPU 核心（第 ⑤ 層）：指令集、Unified Buffer、Weight FIFO、累加器、activation unit、DMA 介面。另附一個最小的 compiler（之後第 ② 層的雛形），用來產生測試程式。
4. **`qemu/` + `tpu/backend.py`**：QEMU 虛擬 PCI 裝置 `tpu-pci`（第 ④ 層）。QEMU 端（C）負責暫存器、DMA、中斷；運算透過 socket 交給 Python 的第 ⑤ 層核心。規格見 [`docs/device.md`](docs/device.md)。
5. **`driver/` + `lib/` + `examples/` + `guest/`**：Linux driver（`/dev/tpu0`）、C 函式庫 `libtpu`、C 範例，以及在 QEMU 裡開機測試用的 Linux guest（第 ①②③ 層）。

## 怎麼使用

| 想做什麼 | 需要 | 怎麼做 |
|---|---|---|
| 看視覺化 | 瀏覽器 | 開 <https://symaa.github.io/tpu-emu/> |
| 跑模擬器 | Python 3 + numpy | `python3 -m systolic`、`python3 -m tpu --mnist-size` |
| 在 VM 裡用 TPU 跑 C 程式 | 再加 QEMU | 照下面的教學 |

## 教學：從下載到在 VM 裡用 TPU 跑自己的 C 程式

以下指令在 macOS（Intel 或 Apple Silicon）和 Linux 上都能用，**不需要 Docker**。第一次做完大約要 20 到 30 分鐘，其中大部分時間是在編譯 QEMU。

### 1. 下載程式碼、安裝工具

```bash
git clone https://github.com/symaa/tpu-emu.git
cd tpu-emu
pip3 install numpy pytest ziglang      # ziglang：在 Mac 上編譯給 VM 跑的 C 程式用

# 編 QEMU 需要的工具
brew install ninja pkg-config glib pixman                              # macOS
# sudo apt install build-essential ninja-build pkg-config \
#      libglib2.0-dev libpixman-1-dev python3-venv                     # Ubuntu / Debian
```

之後的指令都在 `tpu-emu` 資料夾裡執行。

### 2. 編譯加上 TPU 的 QEMU（只需要做一次）

```bash
qemu/build.sh
```

這會下載 QEMU v11.1.4 到 `qemu-src/`，把虛擬 TPU 卡 `tpu-pci` 加進去，再編出 `qemu-src/build/qemu-system-x86_64`，大約需要 10 到 20 分鐘。想先確認 QEMU 和 TPU 能動，可以跑 `python3 -m tpu.qtest --mnist-size`，看到 `matches numpy = True` 就成功了。

### 3. 下載 VM 映像（只需要做一次）

```bash
guest/fetch.sh
```

這會從 GitHub Release 下載兩個檔案到 `guest/out/`，並自動檢查 checksum：

- `vmlinuz`：Linux kernel。
- `initramfs.cpio.gz`：裡面有 TPU driver `tpu.ko`、`libtpu` 的範例程式，以及 busybox。

### 4. 開機試跑

```bash
guest/run.sh --selftest
```

這個指令會依序做以下事情：

1. 在背景啟動 TPU 核心（Python）。
2. 用 QEMU 開一台插著 TPU 卡的 Linux VM。
3. VM 載入 driver，跑 `hello_tpu` 和 `tpu_selftest`。
4. 自動關機。

最後看到 `ALL TESTS PASSED` 就代表整條路都通了。

想自己在 VM 裡操作，就執行 `guest/run.sh`，會進到 VM 的 shell：

```
~ # hello_tpu                          # 2x3 乘 3x2，在 TPU 上算
~ # tpu_selftest
~ # cat /sys/class/misc/tpu0/stats     # driver 統計
```

要離開 QEMU，先按 **Ctrl-A** 再按 **X**。

### 5. 寫自己的 C 程式

C 程式本身在 VM 的 CPU 上執行，矩陣運算則呼叫 `libtpu` 交給 TPU，和 CUDA 的用法相同。TPU 只執行自己的指令集，沒辦法直接跑任意 C 程式。

建立 `my_prog.c`，放在哪裡都可以：

```c
#include <stdio.h>
#include "libtpu.h"

int main(void)
{
    int8_t A[2][3] = { { 1, 2, 3 }, { 4, 5, 6 } };       // int8 輸入
    int8_t W[3][2] = { { 7, 8 }, { 9, 10 }, { 11, 12 } };
    int32_t C[2][2];                                     // int32 輸出
    struct tpu_run run;                                  // 這次執行的統計

    tpu_t *t = tpu_open(NULL, 0);                        // 打開 /dev/tpu0
    if (!t) { perror("tpu_open"); return 1; }

    int err = tpu_matmul(t, &A[0][0], &W[0][0], &C[0][0], 2, 3, 2, &run);
    if (err) { printf("error: %s\n", tpu_strerror(err)); return 1; }

    printf("C = [%d %d; %d %d], %llu cycles\n",
           C[0][0], C[0][1], C[1][0], C[1][1], (unsigned long long)run.cycles);
    tpu_close(t);
    return 0;
}
```

把它放進 VM 並執行：

```bash
guest/add.sh my_prog.c          # 編譯成 x86-64 Linux 執行檔，放進 VM 的 /bin/my_prog
guest/run.sh --run my_prog      # 開機 → 執行 my_prog → 關機
```

```
--- /bin/my_prog
C = [58 64; 139 154], 89 cycles
--- exit code 0
```

- 一次可以加好幾個：`guest/add.sh a.c b.c`。改完程式後重跑 `guest/add.sh` 就會更新。
- 加進去的程式也會出現在互動模式（`guest/run.sh`）的 `/bin` 裡。
- `guest/add.sh --clear` 會把加進去的程式全部移除。
- 想看更完整的例子，可以參考 `examples/my_matmul.c`（隨機矩陣，和 CPU 的結果比對）和 `examples/tpu_selftest.c`（MLP、錯誤處理）。

### libtpu 函式一覽（`lib/libtpu.h`）

| 函式 | 作用 |
|---|---|
| `tpu_open(path, buf_size)` / `tpu_close(t)` | 打開或關閉 TPU。`path` 為 NULL 時用 `/dev/tpu0` |
| `tpu_get_info(t)` | 陣列大小（`rows`、`cols`）、Unified Buffer 和累加器的列數 |
| `tpu_matmul(t, A, W, C, M, K, N, &run)` | `C (int32, MxN) = A (int8, MxK) x W (int8, KxN)`，全部都是 row-major |
| `tpu_mlp(t, X, M, layers, n, Y, &run)` | 多層 int8 dense layer（ReLU 與 requantize），中間結果留在 TPU 上 |
| `tpu_ref_matmul` / `tpu_ref_mlp` | 同樣的運算在 CPU 上算一次，用來對答案 |
| `tpu_strerror(err)` | 錯誤碼轉成文字 |
| `tpu_emit` / `tpu_submit` | 自己寫 TPU 指令（指令集見下方「TPU 核心」一節） |

函式回傳 0 代表成功。`run` 裡有這次的拍數（`cycles`）、MAC 數、指令數，以及各階段的拍數分解（`cyc[5]`）。

### 調整 TPU

```bash
TPU_SIZE=16 guest/run.sh --run my_prog     # 16x16 陣列（預設 8x8）
TPU_MODE=cycle guest/run.sh --run my_prog  # 逐拍模擬 systolic array（慢，但每一拍都真的算）
TPU_CYCLE_NS=1 guest/run.sh --run my_prog  # VM 裡等待的時間 = 拍數 x 1 ns，模擬 1 GHz 硬體
```

### 常見問題

- **`missing guest/out/vmlinuz`**：還沒做第 3 步，或是不在 `tpu-emu` 資料夾裡執行。
- **`missing QEMU`**：還沒做第 2 步。如果 QEMU 編在別的地方，用 `TPU_QEMU=路徑` 指定。
- **`need a compiler for x86-64 Linux`**：執行 `pip3 install ziglang`。
- **改了 driver 或想重建 VM 映像**：需要 Linux（x86-64），或是用 Docker：`docker run --rm --platform linux/amd64 -v "$PWD":/w -w /w ubuntu:24.04 guest/build.sh --deps`。

需要 Python 3.8+ 與 numpy（測試另需 `pytest`，JS 交叉驗證需要 node），視覺化不需要任何安裝。

## 快速開始

```bash
# 4x4 陣列，A 4x8、W 8x8（共 4 個 tile），同時跑兩種模式並比較拍數
python -m systolic

# 自訂大小，並匯出 trace 給視覺化使用（預設匯出「Tile 重疊」模式，加 --no-overlap 匯出另一種）
python -m systolic --rows 4 --cols 4 -M 6 -K 10 -N 7 --trace trace.json

# 測試（含「JS 版與 Python 版 trace 完全相同」的交叉驗證，需要 node）
python -m pytest tests
```

視覺化：線上版 <https://symaa.github.io/tpu-emu/>，或直接用瀏覽器打開 `viz/index.html`（`systolic.js` 要放在同一個資料夾）。

| 操作 | 按鍵 |
|---|---|
| 播放 / 暫停 | Space |
| 下一拍 / 上一拍 | → / ← |
| 回開頭 / 跳到結尾 | Home / End |

- 可調整陣列大小（最大 8×8）與 M、K、N。K、N 比陣列大時，W 會自動切成多個 tile。
- **「Tile 重疊」開關**：切換「逐 tile 排空」與「權重 double buffering」兩種模式，側欄會顯示兩種模式的總拍數比較。
- **時間軸**：三條色帶分別是「W 載入 / A 送入 / 輸出」，顏色代表 tile。重疊模式下可以看到不同 tile 的色帶互相交疊。
- 晶片顏色代表 tile，深淺代表輸出的第幾列（m）。方形是權重（虛線框 = 還在 shift chain 中），圓角是部分和 Σ。
- 每個 PE 有 bank0 / bank1 兩組權重，黑框標示這一拍用的是哪一組。點任一個 PE 會顯示細節。
- 虛線框的 PE 是 zero padding（tile 比陣列小時）。
- 「手動輸入 A / W」可以填自己的矩陣；「📂 載入 trace.json」可以重播 Python 匯出的 trace。

## 資料流（weight-stationary）

計算 `C = A · W`，A 是 M×K、W 是 K×N，陣列是 R×C。

**分塊（tile）**：W 被切成最多 R×C 的 tile（分塊矩陣乘法）：`C[:, nb] = Σ_kb A[:, kb] · W[kb, nb]`。每個 tile 是陣列上的一次「載入權重 + 串流 A」；K 方向的 tile 結果在累加器裡相加。

對每個 tile：

1. **權重載入**：W 的 tile 從頂端一列一列推入 shift chain（最後一列最先推入），R 拍後每個 PE 的 shift register 都拿到自己的權重，再存進（latch）該 tile 使用的 bank（tile t 用 bank `t % 2`）。
2. **串流 A**：driver 每拍送出 A 的一列；經過 skew 延遲線（第 k 列延遲 k 拍）後進入陣列。激活值每拍往右一格，部分和每拍往下一格，每個 PE 做 `Σout = Σin + a × w`。
3. **輸出**：從底部流出的部分和寫進累加器 C。

### 兩種排程

| 模式 | 做法 | 4×4 陣列、A 4×8、W 8×8 |
|---|---|---|
| 逐 tile 排空 | 一個 tile 的輸出全部流出後，才開始載入下一個 tile 的權重 | 64 拍 |
| Tile 重疊 | 下一個 tile 的權重在背景推入 shift chain；每個 PE 等「再前一個 tile」的最後一筆資料離開後，就把新權重存進那個 bank。A 緊接著前一個 tile 送入 | 32 拍 |

重疊模式下，權重切換跟著資料的對角線 wavefront 一格一格推進，所以前一個 tile 還在排空時，下一個 tile 已經在陣列左上角開始計算。

當 M ≥ R 時，權重載入完全被藏起來，A 每拍都能送入，總拍數 = 第一次載入 + `tile 數 × M` + `R + C − 1`（測試 `test_overlap_is_faster_and_hides_weight_loads` 驗證這件事）。M 太小時，權重載入（每個 tile R 拍）跟不上計算，時間軸上會出現空隙。這也是 TPU 需要大 batch 的原因之一。

模擬是 cycle-accurate 的：每一拍所有暫存器的新值都只由上一拍的狀態算出，資料一拍最多移動一個 PE。硬體會自己檢查 hazard：如果某個 tile 的資料抵達 PE 時，對應的 bank 還不是這個 tile 的權重，就丟出 `HazardError`。所有測試（兩種模式、各種大小）都在這個檢查下通過，代表重疊排程是安全的。

## TPU 核心（第 ⑤ 層，`tpu/`）

```bash
python -m tpu                    # 小型 2 層 MLP，8x8 陣列，cycle-accurate
python -m tpu --mnist-size       # 784 -> 128 -> 10、batch 32、16x16 陣列
python -m tpu --show-program     # 印出每一道指令
```

```
host memory --DMA--> Unified Buffer (int8) ----------> 矩陣單元（systolic array）
host memory --DMA--> Weight FIFO (int8 tiles) -------> 矩陣單元
                     矩陣單元 --> 累加器 (int32) --> Activation (ReLU + 量化) --> Unified Buffer
                     Unified Buffer / 累加器 --DMA--> host memory
```

### 指令集（`tpu/isa.py`）

每道指令固定 32 bytes（little-endian），可以直接放在 host（guest）記憶體裡，讓裝置用 DMA 讀取。這就是之後 QEMU 裝置與 kernel driver 之間傳遞的格式。

| 指令 | 運算元 | 作用 |
|---|---|---|
| `READ_HOST_MEMORY` | host_addr, ub_row, rows, cols, stride | host → Unified Buffer（int8） |
| `READ_WEIGHTS` | host_addr, rows, cols, stride | host → Weight FIFO（一個 R×C tile） |
| `MATMUL` | ub_row, acc_row, rows｜flag ACCUMULATE | 取出 FIFO 的 tile，UB × W → 累加器（覆寫或累加） |
| `ACTIVATE` | acc_row, ub_row, rows｜func, shift | ReLU／無，右移 + 四捨五入 + 飽和成 int8 → UB |
| `WRITE_HOST_MEMORY` | src_row, host_addr, rows, cols, stride｜flag FROM_ACC | UB（int8）或累加器（int32）→ host |
| `SYNC` / `HALT` | – | 同步 / 結束 |

### 執行模型

- 裝置只透過 `HostMemory`（`read(addr, n)` / `write(addr, data)`）存取外部記憶體。測試用 bytearray；QEMU 裝置會改成對 guest RAM 做 DMA。`TPUCore.run_from_host(addr, count)` 就是裝置被敲 doorbell 後要做的事。
- 連續的 `READ_WEIGHTS` / `MATMUL` 會一起送進 systolic array 的排程器，所以 tile 重疊（double buffering）在指令層一樣有效。
- `mode="cycle"`：逐拍模擬 systolic array。`mode="fast"`：用 numpy 算結果，拍數由 `estimate_cycles` 計算。測試確認兩種模式的結果與拍數完全相同（7 種陣列大小 × 兩種排程 × 隨機工作），所以跑 MNIST 這種大小時用 fast 模式，幾十毫秒就能完成。
- 陣列外的成本用簡單模型（都在 `TPUConfig` 裡可調）：DMA = 延遲 + bytes / 頻寬；ACTIVATE 每拍處理一列；重疊模式下，除了第一個 tile 之外的權重 DMA 會被矩陣運算遮蓋。
- 統計會分類回報：`dma_in`、`weights`、`matmul`、`activate`、`dma_out` 各花多少拍，以及陣列使用率。
- 錯誤（FIFO 溢位、MATMUL 前沒有載入權重、列數越界、DMA 超出 host 記憶體、累加器 int32 溢位）會丟出 `DeviceError`，之後可對應到裝置的錯誤狀態暫存器。

## QEMU 虛擬裝置（第 ④ 層，`qemu/`、`tpu/backend.py`）

```bash
qemu/build.sh                        # 下載 QEMU v11.1.4 到 ./qemu-src，加入 tpu-pci 後編譯（約 10 分鐘）
python -m tpu.qtest --mnist-size     # 不開 guest，用 qtest 扮演 driver，整條路徑跑一次 MLP
TPU_QEMU=qemu-src/build/qemu-system-x86_64 python -m pytest tests/test_qemu_device.py
```

```
guest driver ──MMIO──▶ tpu-pci（QEMU，C）──socket──▶ tpu.backend（Python）──▶ TPUCore
                           ▲                                │
                           └──── DMA_READ / DMA_WRITE ──────┘（pci_dma_read/write 存取 guest RAM）
```

- **PCI 裝置**：vendor/device `1234:7470`，BAR0 是 4 KiB 的 MMIO 暫存器，支援 bus-master DMA，中斷用 MSI 或 INTx。
- **暫存器**：ID、陣列大小、STATUS（BUSY/DONE/ERROR/READY）、CTRL（START/RESET）、IRQ_STATUS/ACK/ENABLE、程式位址與指令數、錯誤碼，以及上一個工作的拍數、MAC 數和五類拍數分解。
- **`cycle-ns`**：設定後，裝置會依模型算出的拍數，在 *虛擬時間* 裡維持 BUSY，guest 就能看到真實硬體的延遲（`cycle-ns=1` 約等於 1 GHz）。
- **為什麼運算放在 Python**：核心只維護一份，單元測試、視覺化和裝置用的都是同一份。QEMU 端只做匯流排上該做的事，寫法和 vhost-user、vfio-user 這類「裝置拆到外部 process」的做法一樣。
- **測試**（`tests/test_qemu_device.py`，12 個）：
  - 結果對照 numpy，拍數和直接跑核心相同。
  - 中斷：觸發、ACK、遮罩。
  - 連續多個工作。
  - 錯誤情況：錯誤指令、DMA 位址錯誤、空程式、沒有 backend、忙碌時又 START、backend 中途斷線。
  - 執行中 RESET：backend 確認中止前維持 BUSY，被中止工作的 DMA 一律丟棄。

用 MNIST 大小的 MLP（784→128→10，batch 32，16×16 陣列）走完整條 QEMU 路徑：結果與 numpy 相同，共 17,322 拍，和直接跑核心一致，實際耗時約 0.5 秒。

## Linux driver 與 C 函式庫（第 ③② 層，`driver/`、`lib/`）

C 程式照常在 VM 的 CPU 上執行，矩陣運算則呼叫 `libtpu` 交給 TPU，和 CUDA 的分工相同。TPU 本身只執行自己的指令集，不能直接跑任意 C 程式。

```c
tpu_t *t = tpu_open(NULL, 0);                     // 開 /dev/tpu0，mmap 一塊 DMA buffer
tpu_matmul(t, A, W, C, M, K, N, &run);            // C(int32) = A(int8) x W(int8)
tpu_mlp(t, X, batch, layers, nlayers, Y, &run);   // 多層 dense，中間結果留在晶片上
```

一次呼叫的流程：

1. `libtpu` 把資料放進與 TPU 共用的 DMA buffer，並把運算切成 tile、翻成 TPU 指令。指令裡的位址是 buffer 內的 offset。
2. 透過 `ioctl(TPU_IOC_RUN)` 交給 driver。
3. driver 把程式複製到 kernel 自己的 buffer，避免檢查完後又被 user 改掉。接著逐條檢查每個 DMA 存取是否落在這個 process 的 buffer 內，再把 offset 換成 bus address（relocation，GPU driver 送 command buffer 時也是這樣做）。
4. driver 寫暫存器啟動 TPU，然後睡著等 MSI 中斷。
5. 醒來後讀回拍數等統計資料，返回 user space。

- **driver**（`driver/tpu.c`）：
  - PCI probe，使用 32-bit DMA mask（ISA 的位址是 32-bit），中斷用 MSI，退而求其次用 INTx。
  - 每張卡一個 misc device：`/dev/tpu0`、`/dev/tpu1`……
  - `mmap` 提供 DMA-coherent buffer，每個開啟的檔案各一塊，最大 4 MiB。
  - ioctl 有 `INFO`、`RUN`、`RESET`，逾時會自動 reset 裝置。
  - `/sys/class/misc/tpu0/stats` 可以看統計。
  - 介面定義在 `driver/tpu_uapi.h`。
- **libtpu**（`lib/libtpu.c`）：`tpu/compiler.py` 的 C 版，另外附 CPU 參考實作 `tpu_ref_matmul` / `tpu_ref_mlp` 用來對答案。

### 在 QEMU 裡開 Linux 測試

```bash
guest/fetch.sh                  # 下載建好的 guest（GitHub Release），不需要 Docker
# 或自己建（driver / 範例改過之後要重建）：需要 Ubuntu 24.04 x86_64，macOS 用 docker
#   docker run --rm --platform linux/amd64 -v "$PWD":/w -w /w ubuntu:24.04 guest/build.sh --deps
guest/run.sh --selftest         # 開機 → 載入 tpu.ko → 跑 hello_tpu 和 tpu_selftest → 關機
guest/run.sh                    # 互動 shell（Ctrl-A X 離開 QEMU）
TPU_SIZE=16 guest/run.sh        # 換成 16x16 陣列；TPU_CYCLE_NS=1 則模擬 1 GHz 的延遲
```

`guest/build.sh` 會產生以下內容：

- 下載 Ubuntu 的 6.8 kernel 與 headers，並用 headers 編譯 `tpu.ko`。
- 把 C 範例編成 static binary。
- 用 busybox 做成 initramfs。

`tpu_selftest` 會檢查以下項目：

- 各種形狀的矩陣乘與 MLP，結果和 CPU 算的一致。
- driver 會拒絕超出 buffer 的讀取，以及超大 stride 的寫入。
- 錯誤 opcode 由裝置回報錯誤，之後裝置仍然可以正常使用。
- MNIST 大小的 MLP 拍數和 Python 核心算的完全相同：16×16 是 17,322 拍，8×8 是 55,460 拍。

### Compiler（`tpu/compiler.py`，第 ② 層的雛形）

- `tpu_matmul(A, W, cfg)`：int8 × int8 → int32。
- `tpu_mlp(X, layers, cfg)`：多層 int8 dense layer（ReLU + 量化），中間結果留在 Unified Buffer，不回 host。
- `mlp_reference(X, layers)`：numpy 版的同一套運算，用來對答案。

## 檔案

```
systolic/
  array.py      硬體：PE（兩組權重 bank）、weight shift chain、skew 延遲線、hazard 檢查
  driver.py     切 tile、排程（逐 tile / 重疊）、累加器；run_matmul() 回傳 C、拍數、trace
  __main__.py   命令列 demo
viz/
  index.html    視覺化
  systolic.js   與 array.py + driver.py 等價的 JS 版（瀏覽器端即時模擬用）
tpu/
  isa.py        指令集、32-byte 編碼、組譯 / 反組譯
  core.py       TPU 核心：UB、Weight FIFO、累加器、activation、DMA、週期統計
  compiler.py   矩陣運算 → 指令（tpu_matmul、tpu_mlp、build_mlp）
  backend.py    第 ④ 層的 Python 端：透過 socket 把核心提供給 QEMU 裝置
  qtest.py      不開 guest 驅動 QEMU 裝置（PCI 設定、暫存器、guest RAM、中斷）
  __main__.py   MLP demo
qemu/
  hw/misc/tpu_pci.c   QEMU 裝置 tpu-pci
  build.sh            把裝置加進 QEMU 並編譯
driver/
  tpu.c         Linux driver：PCI、/dev/tpuN、mmap DMA buffer、ioctl、位址檢查與 relocation、MSI
  tpu_uapi.h    user space 介面（ioctl、struct）
lib/
  libtpu.[ch]   C 函式庫：程式產生、tpu_matmul、tpu_mlp、CPU 參考實作
examples/
  hello_tpu.c     最小範例：2x3 乘 3x2
  my_matmul.c     自己寫程式的範本：TPU 與 CPU 結果比對
  tpu_selftest.c  在 guest 裡跑的完整自我測試
guest/
  fetch.sh      從 GitHub Release 下載建好的 guest
  add.sh        把自己的 C 程式編好放進 guest（不需重建、不需 Docker）
  mkcpio.py     add.sh 用的 initramfs（cpio）產生器
  build.sh      建 guest（kernel + initramfs）
  run.sh        啟動 backend 與 QEMU 開機（--selftest / --run PROG）
  init          initramfs 的 /init
docs/
  device.md     裝置規格：暫存器表、錯誤碼、driver 流程、socket 協定
tests/
  test_tpu.py                指令編解碼、fast 模式拍數 = cycle-accurate、對照 numpy、錯誤情況
  test_array.py              對照 numpy（兩種模式 × 13 種大小）、拍數公式、時序、hazard
  test_js_matches_python.py  JS 與 Python 的 trace 逐欄位相同
  test_qemu_device.py        經過 QEMU 的完整路徑（沒有編 QEMU 時自動略過）
  test_guest.py              開 Linux guest 跑 C 自我測試（8x8 與 16x16；需要 guest 映像）
```

## 之後擴充成 API → driver → systolic array

第 ⑤④③② 層已完成，① 有 C 範例。接下來：

1. **① 真的 MNIST 推論**：訓練小型 MLP、量化成 int8，在 VM 裡用 `tpu_mlp` 辨識手寫數字並計算準確率。
