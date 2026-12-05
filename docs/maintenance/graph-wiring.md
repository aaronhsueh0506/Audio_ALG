# 圖的埠順序與接線資料（stream/ainr、stream/aiaec、stream/common）

轉出的圖只有一條排序規則，所以埠的順序與 state 配對用位置表示，板端 sample 不需要依模型分支，也不比對名稱。產品在 init 之前，由同一份組態回報它所跑的圖：`ainr_get_graph_info()`／`aiaec_get_graph_info()` 給模型 ID、N、埠（`StreamWiring`，每個 state 埠有 `peer`）；接線表是函式庫內部的只有標頭的表（`graph_io*.h`），sample 不引用。

## 歸屬

| 項目 | 位置 |
|---|---|
| 產品、grid、`N = hop_in / (fft / 2)` 的範圍檢查，延遲（DFN2） | `stream/ainr/ainr.c` 與 `stream/ainr/dfn2_grids.h`（各模型的 grid 表，以 model id 為鍵）、`stream/aiaec/aiaec.c` 與 `stream/aiaec/graph_io_<model>.h`（grid 與 N 由 graph 表決定）；`ainr_init()`／`aiaec_init()` 不回報圖。函式庫不開檔，濾波器組表（filterbank）由呼叫端經 `AinrConfig.fb_fwd`／`fb_inv` 借給它 |
| 一個組態所跑的圖：數字模型 ID、N、埠、AIAEC 的 `input_kind`、AINR 的 `n_bins`、`n_bands`、`queue_frames` | `AinrGraphInfo`（`model_id`、`frames`、`ports`、`n_bins`、`n_bands`、`queue_frames`）／`AiaecGraphInfo`（`model_id`、`frames`、`input_kind`、`ports`），由 `ainr_get_graph_info()`／`aiaec_get_graph_info()` 回報；函式庫不回報檔名 |
| graph 檔與濾波器組表檔的名稱和目錄 | 都是 sample 的：每支 board sample 對每個模型、grid 與 N 都開同一個平放的檔 `SAMPLE_MODEL_DIR "/nvt_model.bin"`，交付哪一個 model.bin 由發布端控管，不在本庫；濾波器組表檔名由 sample 組成 `SAMPLE_TABLE_DIR "/fb_<cfg.sr>_<gi.n_bands>.bin"`（`fb_16000_24.bin`、`fb_32000_28.bin`、`fb_48000_32.bin`；`cfg.sr` 是模型 grid 的取樣率，16 kHz host 上的橋接 sample 用 48000；`SAMPLE_TABLE_DIR` 預設 `/mnt/sd/audio_model/tables`），由 `stream/ainr/ainr.h` 的 `ainr_fb_file_load()` 載入，並核對檔頭的 `n_bins`／`n_bands` 等於 `gi.n_bins`／`gi.n_bands` |
| 這一包的訊號與 head（資料指標、元素數、`[b,c,h,w]`、generation、action、`frame_reset` 控制值） | `StreamWork`（`ainr.h`、`aiaec.h`；函式庫內部的來源是 `stream/common/stream_run.h`），由真實的 pre 呼叫填 |
| 每個登錄的組態的完整接線（訊號、head、state 的數量與 shape） | 函式庫內部的表 `stream/ainr/graph_io_dfn2.h`、`stream/aiaec/graph_io_deepvqe.h`、`stream/aiaec/graph_io_ulcnet.h`（只有標頭，不是客戶標頭）：每個登錄的 `(sr, fft, N)` 一列 `GraphIoRow { sample_rate, fft, frames, input_count, output_count, state_count, input[][4], output[][4] }`：輸入（訊號再接 state）與輸出（head 再接 state）各一串，兩串的最後 `state_count` 個埠是 state，兩端相同；列不帶模型鍵、layout 版號、檔名或 `mask_lookahead`。DFN2 的 `GRAPH_IO_DFN2_ROWS` 由兩個 full 模型共用（shape 與 lookahead 組合無關），`GRAPH_IO_DFN2_LITE_ROWS` 是 lite；DeepVQE-S 與 Align-ULCNet 的列逐列寫出（Align-ULCNet 的 W、D、`ta_bins` 就在列的 shape 裡）。註明所對應的匯出器 |
| 表的機制：列的查找 `graph_io_find(rows, count, sr, fft, frames)`（回列或 NULL）、列的展開 `graph_io_expand(row, &wiring)`（state 配對 `peer`）、`GRAPH_IO_ROW_COUNT(rows)` | `stream/common/graph_io.h`（函式庫內部、SDK 無關、只有標頭；`make -C stream/common test-graph-io`），由 `ainr.c`／`aiaec.c` 引用 |
| 回報給 sample 的型別：`StreamMemReq`、`StreamPortShape`（含 `peer`）、`StreamWiring` | `ainr.h`、`aiaec.h`（兩者各自逐字帶著同一段，同一個 guard `STREAM_COMMON_RUN_H`，可同編一個單元）；`stream/common/stream_run.h` 是函式庫內部的標頭（model stream、`stream_mem.h`、`graph_io.h`、`stream_check.h` 引用），不是客戶標頭，`make -C stream/common check-public-headers` 釘住三份相同；`stream/common/stream_mem.h`（pool 切分、雜湊、飽和轉換）是函式庫內部 |
| 選用的除錯檢查器：打開後的埠 `stream_check_ports(&gi.ports, ...)`、每個區塊的 work `stream_check_work(&gi.ports, &work)`（`StreamDeviceDesc`、`STREAM_PORT_ERR_*`）。`stream_check_ports()` 開圖後驗一次接線（數量、peer、state shape）；`stream_check_work()` 每個區塊只核對 work 的數量、shape、元素數與資料指標是否等於 `gi.ports`：引數為 NULL 或數量超出範圍回 `STREAM_PORT_ERR_NULL`，不符回 `STREAM_PORT_ERR_WORK`（-111） | `stream/common/stream_check.{h,c}`，獨立 debug archive `libstream_check.a`（`make -C stream/common`、`print-lib-path`）；`libainr.a`、`libaiaec.a` 不含它，release 的 board sample 不連結它，SDK makefile 沒有這個連結，也沒有 `stream/common` 的 include 路徑 |
| 每個區塊的執行結果（run status）：`STREAM_RUN_OK`、`STREAM_RUN_NOT_STARTED`、`STREAM_RUN_FAILED` | `ainr.h`、`aiaec.h`（同上，函式庫內部為 `stream/common/stream_run.h`）；sample 把它傳給 `*_postprocess*`，函式庫依它推進 state generation（規則句在 `ainr.h`、`aiaec.h`） |

七支 AI3 sample 的 state 同步寫法相同：只留一個計數 `g_state_gen_seen`（上一次把 NPU state 歸零時函式庫的 generation）；每次送件前，若 `work.state_generation` 不等於它，就把 state 輸入歸零並 flush，成功才更新計數，失敗則該區塊回 `STREAM_RUN_NOT_STARTED`（下一拍再試）。`work.action` 不是 `STREAM_WORK_SUBMIT` 的區塊不送件。回給 `*_postprocess*` 的狀態：`vendor_ai3_net_proc` 之前的任何失敗（核對、拷貝、歸零、`set_buf`）是 `STREAM_RUN_NOT_STARTED`；從 `vendor_ai3_net_proc` 起的失敗（執行、讀回 head）是 `STREAM_RUN_FAILED`；每個 head 都讀回才是 `STREAM_RUN_OK`。sample 不另外記「待恢復」旗標：失敗之後的歸零由函式庫推進的 generation 觸發。編譯開關 `SAMPLE_PROFILE`（計時輸出，預設 1）只管計時；release sample 沒有 pre-check（沒有 `stream_check_ports()`、沒有每個區塊的 `stream_check_work()`），一律編入的只有保護性的檢查：開啟的 graph 的輸入／輸出埠數等於 `gi.ports` 的且放得進陣列、每組 state 兩端的 `zero_point` 為 0 且共用的 host buffer 容得下兩端（`state_ports_guard`）、特徵拷貝進來、輸出綁定與讀回 head 時的元素數。

`ainr.h` 與 `aiaec.h` 不引用 `stream_check.h`；函式庫也沒有只為 graph 接線存在的 state 尺寸常數。每個入口（`*_get_mem_size()`、`*_get_graph_info()`、`*_init()`，PCM 與 `_freq` 兩個 family）對 1..64 內沒有 graph 列的 N 回 `AINR_ERR_NO_GRAPH`／`AIAEC_ERR_NO_GRAPH`（-11）；N 超過 64 先回 `*_ERR_FRAMES_PER_CALL`，檢查順序三個入口相同，`*_get_graph_info()` 的其他拒絕與 `*_get_mem_size()` 完全相同。`graph_io.h`（函式庫內部標頭）的錯誤碼：-301 NULL、-303 ROW（-302、-304、-305、-306 不重用）。

sample 的輸入 buffer（含 state）依 `gi.ports` 配置，也以這個 shape 當作描述交給加速器，所以 graph 與組態不符時，shape 的比對交給加速器 SDK 在 `net_set`／`net_proc` 做；SDK 比對完整 shape 還是只比 size 沒有文件，未驗證。任何埠比對都偵測不到的情況：兩個 full 模型的 48 kHz graph（埠完全相同，16 kHz 時兩個 full 模型本來就用同一個 graph），以及同 shape 的 state 對調順序。

接線表的列：兩個模型各有 16 kHz／fft 256 的 N=1、16 kHz／fft 512 的 N=1 與 N=4、48 kHz／fft 1024 的 N=1 與 N=2，sample 開 `SAMPLE_MODEL_DIR "/nvt_model.bin"`：放的是哪個 grid 與 N 的 graph，就只能跑那個組態，不符由加速器 SDK 在 `net_set`／`net_proc` 處理（見上）。表外的 N（例如 16k／256 的 N=8、16k／512 的 N=8）沒有列，`aiaec_get_mem_size()`、`aiaec_get_graph_info()` 與 `aiaec_init()` 都回 `AIAEC_ERR_NO_GRAPH`。板端一次 1024 點的錄音在 16 kHz 用 fft 512 的 N=4（`--hop-in 1024`）；fft 256 只有 N=1。每列依各模型同 grid 的訓練設定檔：16 kHz／fft 256 依 `config_16k_256.ini`（DeepVQE-S：`align_key_ring` `[1,8,63,33]`、`align_score_history` `[1,8,9,63]`、`h_gru` `[1,1,1,256]`；Align-ULCNet：logit window 9）；16 kHz／fft 512 與 48 kHz 依 `config_16k_512.ini`／`config_48k.ini`，其 `[model]` 即建構子預設（DeepVQE-S sim 4、score window 5、GRU 192；Align-ULCNet logit window 5）。Align-ULCNet 的 window 寫在列的 shape 裡，匯出器以 `SCORE_WINDOW_BY_GRID`（`AIAEC/Align_ULCNet/export_onnx.py`）拒絕 window 不符的 checkpoint。表與組態的對照見 `stream/aiaec/tests/test_aiaec_graph_io.c`。

## 規則

- 輸入 = 訊號輸入，再接 state 輸入；輸出 = head 輸出，再接 state 輸出。
- 第 k 組 state 是輸入 `signal_in_count + k` 與輸出 `head_out_count + k`，兩端形狀相同。
- 輸出的 state 名稱是輸入名稱加 `_out`（只有匯出器端讀名稱）。
- `stream_check_ports()` 的訊息以位置稱呼埠，例如 `input 3 (state 0)`。

| 模型 | 訊號輸入 | head | 輸入／輸出埠數 | state 組數 |
|---|---|---|---|---|
| DFN2 full | 2（`erb`、`spec`） | 3（`erb_mask`、`df_coefs`、`df_alpha`） | 4 ／ 5 | 2（`h_gru`、`df_convp_history`） |
| DFN2 lite | 2 | 1（`erb_mask`） | 3 ／ 2 | 1（`h_gru`） |
| DeepVQE-S | 2（`mic`、`far`） | 1（`output`） | 18 ／ 17 | 16 |
| Align-ULCNet N=1（layout 18） | 4（`error_mag`、`far_mag`、`error_cos`、`error_sin`） | 1（`output`） | 8 ／ 5 | 4 |
| Align-ULCNet N>1（layout 19） | 5（上列加最後一個 `frame_reset`，`[1, 1, 1, N]`） | 1 | 9 ／ 5 | 4 |

Align-ULCNet 只有一個描述產生器：N>1 在訊號輸入的最後多一個 `frame_reset`，由 stream 依逐 hop 事件填進 `StreamWork.inputs`，sample 把它當一般的第五個訊號輸入搬運，沒有特例。N=1 維持 layout 18，圖裡沒有 `frame_reset`，事件 hop 是 BYPASS 區塊。16 kHz／512 的 N=4 包內第 3 個 hop 有事件時 `frame_reset` 為 `0010`。

## Float I/O 模式（FLOAT_IN／FLOAT_OUT）

函式庫與 stream 層的所有 tensor 本來就是 float32（`StreamWork` 的資料指標都是 `float *`），沒有任何量化程式。定點與 float 之間的軟體轉換只在板端 sample：輸入端把 float 轉成定點再送進 NPU，head 讀回時再轉回 float。Float I/O 的目的只有一個：讓 NPU 在開圖時做這兩步（量化與反量化），CPU 不再做。

- 開關是每支 AI3 sample 開頭的編譯期 `#define FLOAT_IN 0`、`#define FLOAT_OUT 0`，預設關閉；沒有執行期旗標，也沒有全域模式結構。`FLOAT_IN` 管訊號輸入，`FLOAT_OUT` 管 head 輸出。
- 這些 model 的 state 就地繼承 input／output 的型別（recurrent state 的輸入與輸出共用同一塊 buffer），所以**要求 `FLOAT_IN == FLOAT_OUT`**；混合設定只適用於不繼承 state 的模型，這裡的 AI3 sample 都不是。混合設定不會被編譯擋下，只有一個編譯期警告（`#warning`，內容為 `FLOAT_IN != FLOAT_OUT: these models inherit the state port types, so FLOAT_IN must equal FLOAT_OUT; ...`）。用 `-Werror` 建置時這個 `#warning` 會變成錯誤。
- State 埠不受這兩個 define 管：它們維持 SDK 回報的型別。state 的清零一律是對 buffer 填位元組 0 並 flush cache，不分 float 與定點：float 的 `0.0f` 全為零位元組；定點則靠 sample 一律編入的 `state_ports_guard` 要求兩端 `zero_point` 為 0，所以能開起來的 graph 不會有需要非零量化零的 state 埠。
- 開 float I/O 只省轉換，不省搬運：函式庫的資料在 host heap，NPU buffer 在 NPU 可見的記憶體，輸入的 `memcpy` 與 cache flush 仍在，head 讀回變成 flush 加 `memcpy(elem * 4 bytes)`。DFN2 的 `df_alpha` 由函式庫在混合時夾到 [0, 1]（`dfn2_process.c`，host 不必再夾），NaN 預填與函式庫的有限值檢查仍在：float head 不會像定點那樣飽和，NPU 輸出的 NaN／Inf 由函式庫拒絕該拍（直通加 generation 前進，見上節 State 的回復）。

### 埠型別

模型永遠是定點；`FLOAT_IN`／`FLOAT_OUT` 只讓硬體在邊界做轉換。SDK 回報的埠型別因此不能當作請求是否生效的依據，sample 不拿請求去比對回報的型別，也沒有對應的錯誤碼，啟動時也不印埠型別。是否生效由板端 A/B（下節）從輸出與時間比對判斷。

### 板端尚未驗證的項目

以下只能上板確認，本庫沒有 SDK 標頭也沒有板子，所以沒有猜：

1. CTRL 位元（`CTRL_BUF_FLOATIN`、`CTRL_BUF_FLOATOUT`）是否也作用在 state 埠。
2. NPU 內建轉換與 host 呼叫的數值是否相等：host 對輸入傳 scale 1.0f，對輸出傳埠的 `scale_ratio`。
3. 現有 `model.bin` 是否直接接受 float I/O，還是工具鏈需要另一個選項並重編。若需要另一個 bin，由發布端交付成 `SAMPLE_MODEL_DIR "/nvt_model.bin"`，函式庫與 sample 不改，也不改 layout 版號。

上板 A/B 的步驟與比對腳本見 `docs/maintenance/float-io-board-ab.md` 與 `docs/maintenance/float_io_compare.py`。

## 依據

- 四種匯出器（`AINR/DeepFilterNet2/export_onnx.py`、`AIAEC/_streaming_export.py` 的 DeepVQE-S、`AIAEC/Align_ULCNet/export_onnx.py` 的 N=1 與 N>1）實際寫出的 ONNX 名稱順序都符合上列規則，匯出器不必改。
- 規則成立時，名稱、角色與配對欄位不必在函式庫與 sample 兩側各維護一份；接線資料只在函式庫內部的 `graph_io_<model>.h` 表裡存一份，sample 經 `*_get_graph_info()` 取得，函式庫與匯出器的一致性由 work view 的測試比對。
- 匯出器的順序或 shape 若改變，`graph_io_<model>.h` 對應的列與本庫的 pin 測試要一起改，不在 sample 裡加特例。

## 驗證

```sh
python3 -m pytest -q AIAEC/tests/test_aiaec_bind_info_pin.py AINR/tests/test_dfn2_port_order.py
make -C stream/common test
make -C stream/ainr test-graph-io
make -C stream/aiaec test-graph-io
```

- `test_aiaec_bind_info_pin.py`（一）用 `make -C stream/aiaec work-dumper` 建的傾印程式（真的 `aiaec_init` 與 `aiaec_preprocess*`，兩個家族各一次），把 `StreamWork` 的訊號與 head（數量、形狀、元素數）依位置比對隨機權重匯出圖的訊號輸入與 head 輸出，並檢查匯出圖的名稱順序與 state 兩端同形狀（DeepVQE-S 與 Align-ULCNet 各 16k/256 N=1、16k/512 N=1、N=4、48k/1024 N=1、N=2）。另固定 16k/512 N=4 第 3 個 hop 事件的 `frame_reset` 為 `0010`、16k/256 N=8 回 `AIAEC_ERR_NO_GRAPH`（-11）、N=65 回 `AIAEC_ERR_FRAMES_PER_CALL`（-5），與 N=1 事件 hop 為沒有任何 tensor 的 BYPASS。傾印程式不印 state：state 不在 `StreamWork` 裡，由（二）的 graph 表比對。
  （二）另用 `make -C stream/aiaec graph-io-dumper`（環境變數 `AIAEC_GRAPH_IO_DUMPER` 可改指別的建置）傾印 `graph_io_deepvqe.h`／`graph_io_ulcnet.h` 的每一列與模型庫的 layout 版本（列本身不帶版號），逐列比對全新匯出的圖：匯出的 metadata 等於傾印出的函式庫 layout 版本、訊號／head／輸入／輸出的數量、每個輸入輸出的 shape、state 名稱與順序、輸出名稱 `<輸入>_out`、state 兩端同 shape，以及 Align-ULCNet N>1 的 `frame_reset` 為最後一個訊號；列集合必須恰為匯出的十個案例。每列的模型用同 grid 設定檔（`config_16k_256.ini`、`config_16k_512.ini`、`config_48k.ini`）的 `[model]`（`training_common.read_model_kwargs`）建立；`test_the_exporter_score_window_table_is_the_c_rows` 另核對 Align-ULCNet 每列的 logit window 等於匯出器 `SCORE_WINDOW_BY_GRID` 的同 grid 值。
- `test_dfn2_port_order.py` 對 DFN2 full 與 lite、N=1 與 8 的匯出圖做名稱順序與 state 形狀檢查，並用 `make -C stream/ainr work-dumper` 依模型各建一支的傾印程式（`EXTRA_CFLAGS=-DAINR_TEST_MODEL_ID=<AINR_MODEL_ID_*>`，共三支，同一份函式庫），把四個登錄列（full 16 kHz/256 的 N=1 與 8、full 與 lite 48 kHz/1024 的 N=1）的 `StreamWork` 對匯出圖的訊號輸入與 head 輸出，另驗沒有列的 N 回 `AINR_ERR_NO_GRAPH`、N=65 回 `AINR_ERR_FRAMES_PER_CALL` 等拒絕碼。它也用 `make -C stream/ainr graph-io-dumper`（`AINR_GRAPH_IO_DUMPER` 可改指別的建置）傾印 `graph_io_dfn2.h` 的每一列（列 id 為 `dfn2_<full|lite>_<sr>_<fft>_n<N>`，不帶 lookahead 後綴；函式庫 layout 版本由傾印程式依模型印出），逐列比對全新匯出的圖（`test_sample_row_equals_a_fresh_export`，項目同上）：每個 48 kHz 的 full 列同時對 mask lookahead 1 與 0 兩份匯出比對，列集合必須恰為登錄的七列（full 六列、lite 一列）。
- `test-graph-io`（`make -C stream/ainr`）對三個模型 ID（`AINR_MODEL_ID_FULL`、`_LITE`、`_FULL_L0`）各跑一次，另驗每個家族的第二個 block 與第一個同形狀，以及 `ainr_get_mem_size()` 的每個拒絕碼（含沒有列的 N 的 `AINR_ERR_NO_GRAPH`）由 `ainr_get_graph_info()` 與三個 init 家族原樣回傳（`*ctx` 為 NULL、`info` 歸零）。
- `stream/common` 的 `test_stream_check` 涵蓋 `stream_check_ports()` 與 `stream_check_work()` 的每條拒絕規則（含定點 state 埠兩端 `zero_point` 必須為 0、work 不符的 `STREAM_PORT_ERR_WORK`）；`test_stream_mem` 涵蓋函式庫內部的 pool 工具。
- 函式庫端的 float head 非有限值回歸：`make -C stream/ainr test-state-generation`（DFN2 三個 head 任一端的 NaN／+Inf／-Inf 都是被拒的 commit，generation 前進）、`make -C stream/aiaec test-block test-packet`（DeepVQE-S taps、Align-ULCNet mask 首尾元素的 Inf，以及有限但使增強後頻譜溢位的 mask）。
- state 的 shape 只在函式庫內部的 `graph_io_<model>.h` 表裡（`stream/ainr/graph_io_dfn2.h`、`stream/aiaec/graph_io_{deepvqe,ulcnet}.h`），沒有另一份。表各列與匯出器的對照有兩層：上面兩個 pytest 對全新匯出逐列比對（埠序、每個登錄 grid 與 N 的形狀、state 順序）；C 端的 `make -C stream/ainr test-graph-io`、`make -C stream/aiaec test-graph-io` 把 `*_get_graph_info()` 回報的每一列（N、模型 ID、埠與 `peer`）對真實 pre 呼叫給出的 `StreamWork` 以 `stream_check_work()` 核對（測試用 `stream_check`，release sample 不連結它）。共用的展開與列查找程式 `stream/common/graph_io.h` 由 `make -C stream/common test-graph-io` 測試。
