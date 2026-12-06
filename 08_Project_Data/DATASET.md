# ECE 253 项目数据集说明（光照不均＋运动模糊）

本目录用公开数据集替代原 proposal 中的“自采 40 页／280 张”，并完成合成数据、数据划分和评价工具。表中数字都由脚本实际生成；可用 `python3 scripts/verify_splits.py` 复查划分和泄漏。

## 1．总览：proposal 原计划 → 现在使用的数据

| 原计划 | 现在使用 | 作用 | 实际规模 |
|---|---|---|---|
| 自采 40 页、280 张真实照片 | **SmartDoc-QA**（Zenodo 5293201，CC-BY-4.0） | 真实手机照片的恢复效果＋OCR 主实验 | 30 份文档 × 2 部手机 × 7 种条件 ＝ **420 张核心图**，已对齐 411 张；另有 4,260 张全集作扩展 |
| 合成退化文档 | SmartDoc-QA 30 份原始电子文档＋10 页自动排版页面 | 训练／微调、PSNR/SSIM；全部有精确原文，可算 CER | **40 页 × 29 ＝ 1,160 个样本**，另有 80 个相机抖动扩展样本 |
| SD7K | SD7K（ICCV 2023）**按文档重新划分** | 训练光照 U-Net | train 1,000 对／val 176 对／test 300 对，选自 263／55／57 份文档 |
| （新增）真实阴影跨数据集测试 | **Kligler**（300 对，25 份文档）＋**Jung**（87 对，85 份文档） | 只测不训 | 387 对 |
| （新增）大规模真实 OCR | **B-MOD**（Zenodo 15310982，CC-BY-4.0） | 文本行级 OCR；检验结论在 23 种设备上是否成立 | 官方 valid：52,091 行／1,888 张照片，已按模糊和光照不均打标签 |
| GoPro（可选） | GoPro 8 对＋**Hradiš 文字去模糊 OCR 测试集**（BMVC 2015） | 确认 MPRNet 运行正确；文字图像上的去模糊测试 | GoPro 8 对；Hradiš 94 块（其中 74 块可算 OCR） |

## 2．SmartDoc-QA：替代自采照片

- 30 份文档：D01–D10 现代文档（英文）、D11–D20 旧行政信件（英文，Tobacco 数据集）、D21–D30 超市和收费站小票（**法文**）。
- 每份文档用 Samsung Galaxy S4 和 Nokia Lumia 920 各拍 71 张。
- 光照：L1 日光；L2 日光＋顶灯；L3 夜间台灯；**L4 台灯＋物体投下局部阴影**；**L5 台灯＋网格阴影**。
- 模糊：Mb1 水平运动；Mb2 二维运动；Ob 失焦（本项目不用）。
- 标注：人工录入的全文转录；拍摄参数写在文件名里。

**对应 proposal 的 7 张结构**（每份文档、每部手机各一套，都是正对拍摄 a0 b0）：

| 角色 | SmartDoc-QA 条件 | 含义 |
|---|---|---|
| reference | S, L2, 无模糊 | 清晰参考 |
| illumination_01 | S, L4, 无模糊 | 物体阴影 |
| illumination_02 | S, L5, 无模糊 | 网格阴影 |
| motion_01 | S, L2, Mb1 | 水平运动（较轻） |
| motion_02 | S, L2, Mb2 | 二维运动（较重） |
| combined_01 | M, L4, Mb2 | 阴影＋运动 |
| combined_02 | M, L3, Mb2 | 台灯光照不均＋运动 |

Samsung 为主实验集，Nokia 为重复集。其余照片（倾斜、失焦等）作为扩展集。

**语言**：英文主实验用 D01–D20。小票 D21–D30 是数字密集的补充集，用 Tesseract `fra` 模型评价，单独报告。小票即使清晰时 CER 也有 0.47–0.62，不要和英文结果平均。

**几何对齐**（必须做）：照片横拍，文档旋转了 90°。直接 OCR 的 CER 约 0.85，所以先对齐到原始文档坐标。`scripts/ocr_eval.py register` 依次尝试：
1. 清晰照片：SIFT＋RANSAC，并检查单应矩阵在几何上是否合理。
2. 模糊照片：在红色背景上检测纸张四边形，方向取自同一文档、同一手机的清晰照片，再用 ECC 细化。
3. 台灯高光干扰或小票时：用文字块矩形对齐。

对齐质量检查：变换后文档内容区里红色背景像素的比例，不超过 2% 视为成功。结果：**411/420 张成功**；280 张英文页全部成功；9 张失败的是严重模糊的小票，已标为 `ok=false`，评价时自动排除。

每张照片的单应矩阵 `H_photo_to_clean` 保存在 `capture_params.json` 中。**恢复后的图像必须用同一个矩阵变换后再 OCR**，这样不同方法比较的是同一几何条件。

**验证集 baseline**（未恢复、对齐后，Tesseract，每页 CER 的平均；结果在 `results/baseline_sdqa_val.csv`）：

| 英文 val | reference | 阴影 01／02 | 运动 01／02 | 阴影＋运动 01／02 |
|---|---|---|---|---|
| Samsung | 0.194* | 0.503 / 0.477 | 0.451 / 0.505 | 0.773 / 0.811 |
| Nokia | 0.038 | 0.620 / 0.584 | 0.510 / 0.855 | 0.950 / 0.784 |

\* 主要来自 D20：这页 Samsung 清晰照片对比度很低，而且全文只有 429 个字符。其余英文页清晰照片的 CER 在 0.001–0.016。**最终报告建议用按字符加权的 CER**（总编辑距离 ÷ 总参考字符数），并附每页结果。

## 3．合成数据

- 清晰来源：30 份 SmartDoc-QA 原始电子文档（PDF 用 200 dpi 渲染、TIF、JPG；小票自动裁到小票区域），加 10 页自动排版的英文页面：
  - R01–R04：小字号或较密正文
  - R05–R07：数字、日期、标点和易混字符（0/O、1/l/I）
  - R08–R10：表格、标题和列表，附单元格坐标 `regions.json`
- 先统一到长边 1,600 像素，再在**线性光照空间**中施加退化：
  - 光照：遮挡物阴影（椭圆、多边形或直边带）＋渐变衰减＋轻微色偏，mild 和 strong 各 1 张
  - 运动：直线核，长度 5／11／21 像素 × 角度 0°／45°／90°
  - 联合：2 × 9 ＝ 18 种，先加阴影再模糊
  - 扩展：每页 2 个 Boracchi–Foi 相机抖动核，单独标记
- 每个样本附带全部参数和实际核矩阵（`<variant>.json`），光照样本另有阴影图（`*_shading.npz`）。
- 划分跟随来源文档：**24／8／8 页 → 696／232／232 个样本**。
- 试验结果（Tesseract CER）：清晰图 0–5.5%；阴影 1–34%；5 像素模糊 2–15%；11 像素 63–81%；21 像素超过 90%。

## 4．SD7K：官方划分有泄漏，已按文档重新划分

检查发现，SD7K 中同一页文档的不同阴影照片共用同一张无阴影图。按无阴影图分组后：
- 全部 7,238 对只来自 **380 份文档**（压缩版 train 有 1 张输入缺少对应目标；压缩版不含 mask）。
- 官方 test 的 73 份文档中，**71 份也出现在官方 train 里**；760 对 test 中有 722 对的无阴影图与 train 中某张**逐字节相同**。

如果用官方 test 评价，模型主要是在已见过的页面上被测。所以本项目把全部样本按文档重新划分：

| 新划分 | 可用 | 选用 |
|---|---|---|
| train | 5,072 对／266 份文档 | 1,000 对（开发子集） |
| val | 1,083 对／57 份文档 | 176 对（55 份文档；79 对可算 OCR） |
| test | 1,083 对／57 份文档 | 300 对（57 份文档；140 对可算 OCR） |

分组方法：无阴影图文件完全相同，或缩略图相关系数大于 0.95，就视为同一文档。manifest 中保留了官方划分（`official_split` 列）。**报告中应说明这一处理。**

## 5．Kligler、Jung、Hradiš（只测不训）

- Kligler 的 300 对只来自 25 份文档，多为手写和插图；Jung 有 87 对、85 份文档，原图仅约 730×510 像素。报告时应同时给出按文档平均的结果。
- 三者都没有原文。CER 用 OCR 读清晰图得到的**伪标准文本**，报告时要注明。只有清楚的印刷页计入 CER（`ocr_usable=True`）：Kligler 69 张、Jung 24 张、Hradiš 74/94 块。其余只算 PSNR/SSIM。
- 小图保持原始分辨率，不放大。
- Hradiš：94 块 512×512 文字图，附真实模糊核（`psf/`）。使用 n_00（无噪声）、n_03、n_06 三个噪声等级；n_00 模糊图相对伪标准文本的 CER 中位数为 0.52。

## 6．B-MOD

- 51.5 万行文本图像（已校正的行裁剪），官方划分为 train 403,744 行／valid 52,091 行／test 59,565 行，并分 easy/medium/hard。
- **官方 test 不公开转录**（由作者服务器评分），所以本项目**用官方 valid 作为 B-MOD 评价集**；本项目不在 B-MOD 上训练。
- 每行计算清晰度（拉普拉斯方差）和背景不均匀度，按分位数打标签：normal 32,750／uneven 8,922／blur 8,922／both 1,497 行（`processed/bmod/valid_eval.csv`）。blur 标签与官方难度高度相关：官方 hard 行中 73% 被标为 blur。
- 试验（每类 150 行，Tesseract CER）：normal 0.31、uneven 0.37、blur 0.65、both 0.72。

## 7．MPRNet 运行检查

`python3 scripts/check_mprnet.py --n 2 --hradis 4`：官方模型定义＋预训练权重（Google Drive 拒绝程序下载，改用 Hugging Face 镜像 `deepinv/MPRNet`，20.13M 参数，与原模型一致）。
- GoPro：PSNR 24.05 → 33.59 dB、26.83 → 35.24 dB，说明推理正确（论文中完整 GoPro 测试集平均为 32.66 dB）。
- Hradiš 文字图：效果不稳定，例如 CER 0.218 → 0.005，但也有几乎无改善或略变差的。这说明只在自然场景上训练的模型不能直接用于文档，支持 proposal 中用文档数据微调的计划。
- CPU 上每张 1280×720 图约需 150 秒，**正式实验请用 GPU 或 Apple MPS**。

## 8．数据划分（固定，不得更改）

- SmartDoc-QA 按文档划分，每类 6／2／2，随机种子 253：
  - train：D01 D02 D03 D05 D06 D08 D11 D12 D14 D16 D17 D19 D22 D23 D25 D28 D29 D30
  - val：D04 D07 D18 D20 D26 D27
  - test：D09 D10 D13 D15 D21 D24
- 合成页面：Dxx 跟随上面的划分；R01–R03、R05、R08、R09 为 train，R04、R06 为 val，R07、R10 为 test。
- SD7K 按上面第 4 节的文档划分；Kligler、Jung、Hradiš 只作 test；B-MOD 只用 valid 评价。
- **测试集不能用来选模型、参数或处理顺序。**目前只在 val 上跑过 baseline。

## 9．目录结构

```
08_Project_Data/
  DATASET.md
  scripts/            build_sdqa.py  build_synthetic.py  render_pages.py  degrade.py
                      ocr_eval.py  prepare_shadow.py  build_bmod.py  check_mprnet.py
                      verify_splits.py  remote_zip.py
  third_party/MPRNet/ 官方模型定义（MIT License）
  raw/                原始下载（不要修改）：smartdoc_qa, sdqa_partial, bmod, sd7k, kligler,
                      jung, hradis, gopro_sample, mprnet_weights
  meta/               sdqa_index.csv, splits_sdqa.json, synthetic_index.csv,
                      shadow_{sd7k,kligler,jung}.csv, bmod_index.csv, hradis_index.csv
  processed/
    sdqa/<split>/Dxx/       transcript.txt, source.*, capture_params.json（含对齐矩阵）,
                            reference.jpg … combined_02.jpg（Samsung）, nokia/*.jpg,
                            rectified/<phone>/*.png
    clean_sources/{sdqa,rendered}/
    synthetic/<split>/<page>/
    shadow/{sd7k,kligler,jung}/<split>/{input,target[,mask],pseudo_transcript}/
    bmod/valid/ + valid_eval.csv
    hradis/{orig,psf,n_00,n_03,n_06,pseudo_transcript}/
  results/            baseline_sdqa_val.csv, baseline_synthetic_train.csv, mprnet_check/
  logs/
```

## 10．常用命令

```bash
cd 08_Project_Data
python3 scripts/verify_splits.py                       # 划分／泄漏检查
python3 scripts/ocr_eval.py baseline --split val       # SmartDoc-QA 验证集 OCR
python3 scripts/ocr_eval.py synthetic --split val      # 合成验证集 OCR
python3 scripts/build_sdqa.py organize --extended      # 抽取扩展集（4,260 张）
python3 scripts/check_mprnet.py --n 2 --hradis 4       # MPRNet 运行检查
```

依赖：Python 3.9、numpy、opencv-python、Pillow、scipy、torch、pytesseract、jiwer、gdown；Tesseract 5（`eng`、`fra`）和 poppler（`pdftoppm`）。

## 11．引用

- Nayef et al., *SmartDoc-QA*, ICDAR/CBDAR 2015.
- Kišš, Hradiš, Kodym, *Brno Mobile OCR Dataset*, ICDAR 2019.
- Li et al., *High-Resolution Document Shadow Removal …* (SD7K), ICCV 2023.
- Kligler et al., *Document Enhancement Using Visibility Detection*, CVPR 2018；Jung et al., *Water-Filling*, ACCV 2018.
- Hradiš et al., *Convolutional Neural Networks for Direct Text Deblurring*, BMVC 2015.
- Boracchi & Foi, *Modeling the Performance of Image Restoration From Motion Blur*, IEEE TIP 2012.
- Nah et al., GoPro, CVPR 2017；Zamir et al., *MPRNet*, CVPR 2021.
