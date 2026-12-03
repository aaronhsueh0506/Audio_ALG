# AINR 發布資料（DFN2 full／lite）

客戶介面是 `AinrConfig { sr, fft, hop_in, erb_fwd, erb_inv, n_erb, model_id }`：三個格點值、模型 ID，加上該 grid 的 ERB 表與其 band 數 n_erb（表借用，由 sample 載入；n_erb 不等於 grid 的以 `AINR_ERR_ERB_TABLES` 拒絕）。下列資料屬於產品建置與發布，不放客戶頁面。來源是 `stream/ainr/ainr.h`、`stream/ainr/dfn2_grids.h`（綁定模型的 grid 表）與 `stream/ainr/graph_io_dfn2.h`（函式庫內部的 graph 表，經 `ainr_get_graph_info()` 回報）；本筆記只做索引，數值以原始碼為準。

## 模型選擇

- 模型由呼叫端在 `AinrConfig.model_id` 指定（`ainr.h` 的巨集；標頭不出現模型名稱）；`AINR_MODEL_ID_NONE`（0）與未知值在每個入口（`ainr_get_mem_size()`／`ainr_get_graph_info()`／`ainr_init()`，兩個 family）都回 `AINR_ERR_MODEL_ID`，沒有預設模型。`AinrGraphInfo.model_id` 回報同一個值。
- 沒有產品標頭與編譯期綁定（`ainr_product.h`、`AINR_PRODUCT_MODEL_ID` 已移除）。一個 `libainr.a`（與一個 `libdfn2_stream.a`）服務三個模型：lite 是 mask-only 模型，由 `DFN2GridSpec.mask_only = 1` 在執行期選定（`dfn2_grids.h` 的 lite 列），不是建置開關。`AINR_ERR_MODEL_ID` 只對 `AINR_MODEL_ID_NONE` 與未知值回。

| ID 常數 | 值 | 模型 |
|---|---:|---|
| `AINR_MODEL_ID_FULL` | 1 | full，48 kHz 的 mask_lookahead 1 |
| `AINR_MODEL_ID_LITE` | 2 | lite（mask-only），48 kHz 的 mask_lookahead 1 |
| `AINR_MODEL_ID_FULL_L0` | 3 | full，所有 grid 的 mask_lookahead 0 |

ID 數值在發布紀錄指定正式值之前是暫定。量化資料夾不是函式庫的選擇，由 sample 的 `SAMPLE_MODEL_DIR` 決定；sample 以 `SAMPLE_MODEL_ID`（數字，可用 `-D` 覆蓋）填 `cfg.model_id`。`make -C stream/ainr test-ainr-model-id` 涵蓋模型選擇：NONE 與未知值回 `AINR_ERR_MODEL_ID`，三個模型各自解析自己的 grid。

## Grid 表的模型欄位

這些欄位由 checkpoint 決定，`dfn2_grids.h` 每個 (模型, sr, fft) 帶一組：

| 產品 | sr／fft | n_erb | df_bins | df_order | mask lookahead | df lookahead | sample 表中的 N |
|---|---|---:|---:|---:|---:|---:|---|
| full | 16000／256 | 24 | 96 | 5 | 0 | 0 | 1、8 |
| full | 48000／1024 | 32 | 96 | 5 | 1 | 1 | 1、2 |
| lite | 48000／1024 | 32 | 96 | 0 | 1 | 0 | 1 |
| full，mask_lookahead 0 的模型（`AINR_MODEL_ID_FULL_L0`） | 16000／256 | 24 | 96 | 5 | 0 | 0 | 1、8 |
| 同上 | 32000／512 | 28 | 96 | 5 | 0 | 0 | 1、4 |
| 同上 | 48000／1024 | 32 | 96 | 5 | 0 | 0 | 1、2 |

函式庫接受所選模型（`cfg.model_id`）的 grid 上任何 1..64 的 N（`AINR_ERR_FRAMES_PER_CALL` 只在 N 超過 64 時回）；哪個 N 有 graph 是函式庫內部的 `graph_io_dfn2.h` 表，沒有列的組態由 `ainr_get_graph_info()` 回 `AINR_ERR_NO_GRAPH`（-11），sample 在任何 SDK 呼叫之前拒絕。

N>1 在任何 mask lookahead 都可用：full 的 48 kHz／1024 有 N = 1、2 兩列（同一個 checkpoint；第一包的前 M 個 head 屬於串流開始之前的 frame，輸出靜音，加速器的遞迴 state 比 N=1 多看過 M 個 frame），lite 沒有 N>1 的列。mask_lookahead 0 的模型另有一組列：板端以 1024 樣本一塊錄音時 N = 1024／模型 hop（16 kHz 為 8、32 kHz 為 4、48 kHz 為 2），一包是一次 job、沒有額外延遲。這個模型是自己的 id，因為它的 48 kHz／1024 與 mask_lookahead 1 的模型是 shape 相同的不同 graph：graph 表的鍵是 (模型, sr, fft, N, `mask_lookahead`)，`mask_lookahead` 由 `cfg.model_id` 所選的模型決定（不另外出現在 `AinrConfig`，也不在 `AinrGraphInfo`）；其 df lookahead 暫取 0（交付的 graph 才是準）。

## Graph 與 ERB 檔

- `graph_io_dfn2.h` 的每一列帶 graph 檔在模型目錄下的相對路徑（`AinrGraphInfo.file`）：`dfn2/nvt_model_16k_n1.bin`、`dfn2/nvt_model_16k_n8.bin`、`dfn2/nvt_model_48k_n1.bin`、`dfn2/nvt_model_48k_n2.bin`；mask_lookahead 0 的模型自己的 `dfn2_l0/nvt_model_48k_n1.bin`、`dfn2_l0/nvt_model_48k_n2.bin`、`dfn2_l0/nvt_model_32k_n1.bin`、`dfn2_l0/nvt_model_32k_n4.bin`（其 16 kHz 兩列與 full 同檔）；lite 的 `dfn2_lite/nvt_model_48k_n1.bin`。DeepVQE-S 與 Align-ULCNet 每個模型一個檔（`deepvqes/nvt_model.bin`、`alignulcnet/nvt_model.bin`，見 `graph_io_deepvqes.h`、`graph_io_alignulcnet.h`），開圖後的埠檢查拒絕其他 grid 或 N 的 graph。
- 檔案路徑與量化資料夾是 sample 的：sample 開 `SAMPLE_MODEL_DIR "/" gi.file`（巨集，預設 `/mnt/sd/audio_model/16x16`）。不同量化放在不同資料夾，檔名相同。
- ERB 矩陣檔依 `(sr, n_erb)` 命名，與量化無關，形如 `fb_<sr>_<n_erb>.bin`（`ainr_get_graph_info()` 的 `gi.erb_file` 給名稱，連同 `gi.n_bins`、`gi.n_erb`，`ainr_init()` 之前就要）。sample 以 `stream/ainr/ainr_erb_file.h` 的 `ainr_erb_file_load()` 從 `SAMPLE_TABLE_DIR`（預設 `/mnt/sd/audio_model/tables`）讀入，把兩個表指標與 `n_erb = gi.n_erb` 放進 `AinrConfig`。格式見 `docs/html/models/dfn2/reference/grid.html` 的 ERB 一節（`export_erb_matrix.py --format bin` 的 `erb_matrix.bin` 改名）。
- 登錄的 graph 是否已交付、量化版本是否與該列的 grid 與 N 相符，本庫沒有核對紀錄。full 16 kHz／256／N=8 與 mask_lookahead 0 模型的 32 kHz、48 kHz 各列都只有檔名；交付與是否相符待交付端確認。

## 驗收入口

```sh
make -C stream/ainr test                 # dfn2、freq、latency、blocks、freq-nonfinite、state-generation、pool-gates、atten-lim、model-id、graph-io、link-only
make -C stream test                      # 單一 libai_audio.a：兩個標頭的每個模型 ID
```

`make -C stream/ainr test` 是單一命令：各模型的測項對 full 與 lite（`-DAINR_TEST_MODEL_ID=AINR_MODEL_ID_LITE`）各跑一次，`test-ainr-graph-io` 跑三個 ID，`test-link-only-ainr` 連結同一個 archive 並跑 full 與 lite。

這些測項以主機與替身加速器執行，不涉及正式 graph、SDK 或目標板。
