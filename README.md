# zmciv Invoice OCR（私服发票 OCR 服务）

替代原厂云端 Glority OCR 的**本地发票识别服务**，为致远 OA「协同票据管理」插件（zmciv/lexmisciv）提供与云端完全兼容的识别接口。

**架构一句话**：PaddleOCR（PP-OCRv4 mobile）只负责把图变成文字；**发票类型判断、字段提取、明细表格解析全部是代码规则**。对外暴露 4 个 HTTP 接口，OA 插件把 `PS_ADDRESS` 指过来即可切换，无需改插件逻辑。

## 特性

- **载体分流**：数电票 XML（`<EInvoice>` 结构化直读）、OFD（zip 容器文本块重建）、PDF 文本层直解（pdftotext/pymupdf）、图片 OCR 四条路径，互不影响
- **多页合集**：每页一张的合集 PDF 逐页解析；两页一张的自动按号码合并；无文本层扫描件逐页渲染 + 页内拼版切块
- **插件命名空间类型码**：10108/10107/10503/10500/10505/10400/20105…（不是 Glority 语义），details 按插件 APIFieldMapping 大小写别名双写输出
- **四级兜底链**（透视矫正 → CLAHE 增强 → 旋转重试 → 出租车日期裁带），全部条件触发，正常件零开销
- **非票据拒识**：兜底类型 10400 且票面无任何票据要素 → 返回空，防止仪表盘照片被当发票
- **生产实测**：41,180 张真实发票全量正确性审计通过率 **98.93%**；数电票文本层路径 0.1s/张，图片 0.65s/张（32C MKLDNN）

## 接口

| 端点 | 方法 | 调用方 | 说明 |
|---|---|---|---|
| `/v1/item/get_multiple_items_info` | POST | 识别弹窗 discernFile→getOcrMap | **主接口**，`{"image_data": base64}` → Glority 兼容 identify_results 数组（多张） |
| `/v1/item/get_item_info` | POST | 旧单票链路 | 同上取首张 |
| `/api/psb/pdf` | POST | PDF 页签 analysisPDF→analysisPDFPSB | PSB 兼容封套（**当前只回第 1 张**） |
| `/debug/ocr` | POST | 调试 | 额外返回 `_text`（OCR 原文/文本层） |
| `/healthz` | GET | 探活 | — |

响应示例：

```json
{ "result": 1, "response": { "data": { "identify_results": [
    { "type": "10108", "InvoiceNumber": "2632...",
      "details": { "number": "...", "total": "...", "items": [ ... ] } } ] } } }
```

## 快速开始

```bash
# 1) 依赖（Python 3.12）
pip install -r requirements.txt

# 2) 模型：PP-OCRv4 mobile det/rec + ppocr_keys_v1.txt 放入 ./models
#    （官方 bcebos 下载，目录见 systemd unit 的 OCR_MODEL_DIR）

# 3) poppler（pdftotext/pdftoppm）放入 tools/poppler/，或加入 PATH
#    Linux: apt install poppler-utils；Windows: 下载 poppler for Windows

# 4) 启动
uvicorn app.main:app --host 0.0.0.0 --port 30096 --workers 4

# 5) 验证
curl -s http://127.0.0.1:30096/healthz
```

**购买方/销售方方向识别**：设置环境变量 `OCR_OUR_COMPANY=贵司单位名`（多个用逗号分隔）；未设置时按票面出现顺序判方向。

OA 侧切换（SQL，`PS_KEY` 必须 = `'ocr'`）：

```sql
UPDATE LEXMISCIV_PUBLICSETTING
SET PS_ADDRESS='http://<host>:30096', PS_STATUS=1
WHERE PS_KEY='ocr';
```

## 生产部署（Linux，推荐）

`deploy/zmciv-ocr.service` 为 systemd unit 全文（32C/32G 实测调优：MKLDNN 开、4 worker × 4 线程、`--limit-max-requests 200` 计划内 worker 回收防内存池膨胀、OCR_MAX_SIDE=4000 OOM 防护）。

详细架构、识别管线代码级解析、训练闭环方法论见 [docs/私服OCR服务详解.html](docs/私服OCR服务详解.html)。

## 测试

```bash
python -m unittest tests.test_types   # 13 个用例：票种判定 + 各票种提取器
```

## 目录结构

```
app/extract.py   识别核心：载体分流 / detect_type / 各票种提取器 / 兜底链
app/main.py      FastAPI 端点 + details 归一（APIFieldMapping 别名双写）
tests/           13 个单测（票种判定 + 提取器回归）
deploy/          systemd unit
docs/            HTML 详解文档（代码级）
```

## 已知边界

- 重度点阵/盖章票：OCR 物理极限（点阵 0↔8 混淆、金额被章压住）
- `/api/psb/pdf` 多张合集 PDF 只回第 1 张（主接口无此问题）
- 数电票票面不印校验码/地址电话/开户行账号，相应字段缺失属正常
- 本地不做票税宝验真（PSB ValidateCode 留空，由插件 mc_tosystem 策略处理）
