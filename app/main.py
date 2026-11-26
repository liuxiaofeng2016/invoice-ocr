# -*- coding: utf-8 -*-
"""Glority-compatible invoice OCR service (private OCR for Seeyon zmciv)."""
import json
import logging
import os
import re
import time
import urllib.parse
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from .extract import decode_image_data, recognize

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("invoice-ocr")

app = FastAPI(title="invoice-ocr", version="1.0.0")


@app.on_event("startup")
def _warmup_ocr_engine() -> None:
    try:
        from .extract import _get_paddle_engine
        _get_paddle_engine()
        log.info("PaddleOCR engine warmed up")
    except Exception:
        log.exception("PaddleOCR warmup failed")


class OcrRequest(BaseModel):
    app_key: str | None = None
    timestamp: str | None = None
    token: str | None = None
    image_data: str | None = None
    image_url: str | None = None
    image_file: str | None = None
    # 兼容插件可能多传的字段
    data: Dict[str, Any] | None = None


class PsbPdfRequest(BaseModel):
    """PSB /pdf 契约：analysisPDFPSB 的入参。"""
    dogid: str | None = None
    mc_taxno: str | None = None
    enterpriseId: str | None = None
    base64File: str | None = None
    fileExtension: str | None = None
    enableValidate: bool | None = None
    userId: Any | None = None


def _first_item_rate(items) -> str:
    """主表税率缺失时取明细行税率（纯填充，2026-11-25 体检：124 张全电票主表税率空但明细有）。"""
    for row in items or []:
        if not isinstance(row, dict):
            continue
        v = row.get("tax_rate") or row.get("TaxRate")
        if v:
            return _rate_to_decimal(v)
    return ""


def _rate_to_decimal(val) -> str:
    """VAT 税率统一输出小数形式（票面 3% → 0.03），与插件税率列显示一致（2026-11-25 用户指定）。"""
    raw = str(val or "").strip()
    if not raw:
        return ""
    m = re.fullmatch(r"(\d{1,3}(?:\.\d+)?)\s*%", raw)
    if m:
        try:
            return ("%g" % (float(m.group(1)) / 100.0))
        except ValueError:
            return raw
    return raw


_CATEGORY_NAMES = {
    "10100": "增值税专用发票",
    "10101": "增值税普通发票",
    "10102": "增值税电子普通发票",
    "10103": "增值税普通发票（卷票）",
    "10104": "机动车销售统一发票",
    "10105": "二手车销售统一发票",
    "10107": "电子发票（增值税专用发票）",
    "10108": "电子发票（普通发票）",
    "10200": "定额发票",
    "10203": "定额发票",
    "10400": "通用机打发票",
    "10500": "出租车票",
    "10503": "火车票",
    "10505": "车船票",
    "10506": "飞机行程单",
    "10507": "过路费",
    "20105": "出行行程单",
}

# APIFieldMapping 对不同票种分别使用大写（im/tt/xt/pt/vi/uv）与小写（pri/si/bi/ri/ddi）键名。
# 输出 details 时同时给出两套键，避免因大小写不一致导致页面字段落空（2026-11-25）。
_DETAIL_ALIAS = {
    "code": "InvoiceCode", "number": "InvoiceNumber", "date": "InvoiceDate",
    "total": "Amount", "pretax_amount": "TotalPrice", "tax": "TotalTaxPrice",
    "buyer": "BuyerCompany", "buyer_tax_id": "BuyerTaxCode",
    "seller": "InvoiceCompany", "seller_tax_id": "TaxpayerCode",
    "check_code": "InvoiceCheckCode", "item_names": "BuyContent",
    "machine_code": "MachineCode", "remark": "InvoiceComment",
    "tax_rate": "Taxrate",
    # 插件 APIFieldMapping 里这几列的名字与我们的键名完全不同，不加别名页面格子恒空（2026-11-25 体检发现）
    "buyer_addr_tel": "BuyerContact",        # im_buyeraddress 购买方地址电话
    "seller_addr_tel": "Contact",            # im_saleraddress 销售方地址电话
    "buyer_bank_account": "BuyerBankAccount",  # im_buyerbankno 购买方银行及账号
    "seller_bank_account": "BankAccount",    # im_salerbankno 销售方银行及账号
}
_ITEM_ALIAS = {
    "name": "Name", "specification": "SpecModel", "unit": "MeasureUnit",
    "quantity": "Qty", "price": "Price", "total": "Amount",
    "tax_rate": "TaxRate", "tax": "TaxPrice",
}
_TYPE_ALIAS = {
    # 火车票（tt_*）
    "10503": {"TrainUserName": "name", "TrainNumber": "train_number",
              "TrainDeparture": "station_geton", "TrainDestination": "station_getoff"},
    # 飞机行程单（pt_*）
    "10506": {"UserName": "user_name", "Departure": "from", "Destination": "to",
              "TicketPrice": "fare", "PrintingSerial": "number",
              "CADevelopmentFund": "caac_development_fund"},
    # 机动车（vi_*）
    "10104": {"BuyerCompany": "buyer", "BuyerTaxCode": "buyer_tax_id",
              "InvoiceCompany": "seller", "TaxpayerCode": "seller_tax_id",
              "CarType": "car_type", "CarModel": "car_model",
              "CertificateNumber": "certificate_number",
              "VehicleIdentificationCode": "car_engine_code",
              "MachineCode": "machine_code"},
    # 二手车（uv_*）
    "10105": {"BuyerCompany": "buyer", "BuyerTaxCode": "buyer_tax_id",
              "InvoiceCompany": "seller", "TaxpayerCode": "seller_tax_id",
              "CarType": "car_type", "LicensePlate": "license_plate",
              "RegistrationNumber": "registration_number",
              "VehicleIdentificationCode": "car_engine_code"},
}


def _extract_image(req: OcrRequest) -> bytes:
    image_data = req.image_data
    if not image_data and req.data:
        image_data = req.data.get("image_data")
    if not image_data:
        raise HTTPException(status_code=400, detail="image_data is required")
    try:
        return decode_image_data(image_data)
    except Exception as e:
        raise HTTPException(status_code=400, detail="invalid image_data: %s" % e)


async def _read_request_payload(request: Request) -> dict:
    """兼容 JSON、form-urlencoded，并保留原始请求体用于兜底解析。"""
    raw = await request.body()
    text = raw.decode("utf-8", "replace")
    content_type = (request.headers.get("content-type") or "").lower()

    if "application/json" in content_type:
        try:
            payload = json.loads(text)
            if isinstance(payload, dict):
                payload["__raw__"] = text
                return payload
        except Exception:
            pass
        return {"__raw__": text}

    try:
        parsed = urllib.parse.parse_qs(text, keep_blank_values=True)
        payload = {
            key: (values[0] if len(values) == 1 else values)
            for key, values in parsed.items()
        }
        payload["__raw__"] = text
        return payload
    except Exception:
        return {"__raw__": text}


def _extract_image_from_data_value(value: Any) -> str | None:
    """兼容 data 的三种形式：dict、Java Map.toString()、JSON 字符串。"""
    if isinstance(value, dict):
        return value.get("image_data")
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text:
        return None

    # 有些客户端会把 data 再 URL 编码一层
    for _ in range(3):
        decoded = urllib.parse.unquote(text)
        if decoded == text:
            break
        text = decoded

    text = text.strip().strip('"').strip("'")

    # Java Map.toString(): {image_data=JVBERi0...}
    marker = "image_data="
    index = text.find(marker)
    if index >= 0:
        start = index + len(marker)
        end = text.find("}", start)
        if end < 0:
            end = len(text)
        return text[start:end].strip().strip('"').strip("'")

    # JSON: {"image_data":"JVBERi0..."}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed.get("image_data")
    except Exception:
        pass
    return None


def _extract_image_from_payload(payload: dict) -> bytes:
    data_value = payload.get("data")
    image_data = payload.get("image_data")
    if not image_data:
        image_data = _extract_image_from_data_value(data_value)
    if not image_data:
        raw = payload.get("__raw__")
        if raw:
            decoded = raw
            for _ in range(3):
                unquoted = urllib.parse.unquote(decoded)
                if unquoted == decoded:
                    break
                decoded = unquoted
            match = re.search(
                r'image_data["\']?\s*[=:]\s*["\']?([A-Za-z0-9+/=\s]{100,})',
                decoded,
                re.IGNORECASE,
            )
            if match:
                image_data = re.sub(r"\s+", "", match.group(1))
    if not image_data:
        log.warning(
            "OCR payload missing image_data: keys=%s image_len=%s data_type=%s data_len=%s data_prefix=%r",
            list(payload.keys()),
            len(str(payload.get("image_data") or "")),
            type(data_value).__name__,
            len(str(data_value or "")),
            str(data_value or "")[:160],
        )
        raise HTTPException(status_code=400, detail="image_data is required")
    try:
        return decode_image_data(str(image_data))
    except Exception as e:
        raise HTTPException(status_code=400, detail="invalid image_data: %s" % e)


def _public_result(body: dict, include_text: bool = False) -> dict:
    out = {k: v for k, v in body.items() if not k.startswith("_")}
    if include_text:
        out["_text"] = body.get("_text", "")
    return out


def _normalize_glority_body(body: dict) -> dict:
    """按插件 APIFieldMapping 的模板键输出 details，覆盖各票种。"""
    try:
        items = body.get("response", {}).get("data", {}).get("identify_results", [])
        for item in items:
            if not isinstance(item, dict) or "details" in item:
                continue

            type_code = str(item.get("type") or "")
            invoice_items = item.get("InvoicesDetail") or []

            def value(*keys: str) -> str:
                for key in keys:
                    raw = item.get(key)
                    if raw is not None and str(raw) != "":
                        return str(raw)
                return ""

            code = value("InvoiceCode")
            number = value("InvoiceNumber")
            date = value("InvoiceDate")
            pretax = value("TotalPrice", "Amount")
            total = value("Amount", "TotalPrice")
            tax = value("TotalTaxPrice")
            # 主表税额缺失时用明细税额合计补（纯填充：已有值不动，2026-11-25 体检发现 330 张全电票税额空）
            if not tax and invoice_items:
                try:
                    _s = sum(float(str(r.get("tax") or r.get("TaxPrice") or 0).replace(",", "") or 0)
                             for r in invoice_items)
                    if _s:
                        tax = "%.2f" % _s
                except (TypeError, ValueError):
                    pass
            check_code = value("InvoiceCheckCode")
            seller = value("InvoiceCompany")
            seller_tax = value("TaxpayerCode")
            buyer = value("BuyerCompany")
            buyer_tax = value("BuyerTaxCode")
            item_names = value("BuyContent")
            machine_code = value("MachineCode")
            remark = value("InvoiceComment")

            vat_details = {
                "code": code,
                "number": number,
                "date": date,
                "pretax_amount": pretax,
                "total": total,
                "tax": tax,
                "check_code": check_code,
                "seller": seller,
                "seller_tax_id": seller_tax,
                "item_names": item_names,
                "buyer": buyer,
                "buyer_tax_id": buyer_tax,
                # 插件主表 im_tax（税率）需要该键，缺了页面「税率」列恒空（2026-11-25）
                "tax_rate": _rate_to_decimal(value("Taxrate")) or _first_item_rate(invoice_items),
                "machine_code": machine_code,
                "receiptor": value("Receiptor"),
                "reviewer": value("Reviewer"),
                "issuer": value("Issuer"),
                "remark": remark,
                "code_confirm": "",
                "number_confirm": "",
                "block_chain": "",
                "buyer_addr_tel": value("BuyerAddrTel"),
                "buyer_bank_account": value("BuyerBankAccount"),
                "seller_addr_tel": value("SellerAddrTel"),
                "seller_bank_account": value("SellerBankAccount"),
                "company_seal": "",
                "company_seal_dept": "",
                "company_seal_num": "",
                "items": invoice_items,
            }

            if type_code in ("10100", "10101", "10102", "10103", "10107", "10108"):
                details = vat_details
            elif type_code == "10104":
                details = {
                    "code": code, "number": number, "date": date,
                    "pretax_amount": value("TotalPriceNoTax", "TotalPrice", "Amount"),
                    "machine_id": value("MachineId"), "total": total,
                    "tax": tax, "seller": seller, "seller_tax_id": seller_tax,
                    "buyer": buyer, "buyer_id": buyer_tax, "machine_code": machine_code,
                    "seller_bank_account": "", "company_seal": "",
                    "company_seal_dept": "", "company_seal_num": "",
                    "tax_rate": value("TaxRate"), "origin": value("Origin"),
                    "certificate_number": value("CertificateNumber"),
                    "car_type": value("CarType"), "tax_authorities": value("TaxAuthorities"),
                    "machine_number": value("MachineNumber"),
                    "car_engine_code": value("CarEngineCode"), "car_model": value("CarModel"),
                    "address": value("Address"), "tax_authorities_code": value("TaxAuthoritiesCode"),
                    "phone": value("Phone"), "account": value("Account"),
                    "max_people_num": value("MaxPeopleNum"), "issuer": value("Issuer"),
                    "tonnage": value("Tonnage"), "car_code": value("CarCode"),
                }
            elif type_code == "10105":
                details = {
                    "code": code, "number": number, "date": date, "total": total,
                    "seller": seller, "seller_id": seller_tax,
                    "seller_address": value("SellerAddress"), "seller_tel": value("SellerTel"),
                    "buyer": buyer, "buyer_id": buyer_tax,
                    "buyer_address": value("BuyerAddress"), "buyer_tel": value("BuyerTel"),
                    "machine_code": machine_code, "machine_number": value("MachineNumber"),
                    "company_seal": "", "company_seal_dept": "", "company_seal_num": "",
                    "car_type": value("CarType"), "car_model": value("CarModel"),
                    "issuer": value("Issuer"), "machine_id": value("MachineId"),
                    "company_name": value("CompanyName"), "company_tax_id": value("CompanyTaxId"),
                    "company_address": value("CompanyAddress"),
                    "company_bank_account": value("CompanyBankAccount"),
                    "company_phone": value("CompanyPhone"),
                    "car_code": value("CarCode"), "license_plate": value("LicensePlate"),
                    "registration_number": value("RegistrationNumber"),
                }
            elif type_code in ("10200", "10203"):
                details = {
                    "code": code,
                    "number": number,
                    "total": total,
                    "company_seal": "",
                    "buyer": buyer, "seller": seller,
                }
            elif type_code == "10400":
                details = vat_details
            elif type_code == "10500":
                details = {
                    "code": code, "number": number, "date": date,
                    "time_geton": value("TimeGeton"), "time_getoff": value("TimeGetoff"),
                    "mileage": value("Mileage"), "total": total, "place": value("Place"),
                    "license_plate": value("LicensePlate"), "surcharge": value("Surcharge"),
                    "buyer": buyer, "seller": seller,
                }
            elif type_code == "10503":
                details = {
                    "date": date, "seat": value("Seat"), "number": number,
                    "station_getoff": value("StationGetoff"), "total": total,
                    "user_id": value("UserId"), "train_number": value("TrainNumber"),
                    "name": value("UserName"), "station_geton": value("StationGeton"),
                    "serial_number": value("SerialNumber"), "time": value("Time"),
                    "gate_number": value("GateNumber"), "seat_number": value("SeatNumber"),
                    "pick_up_address": value("PickUpAddress"),
                    "buyer": buyer, "seller": seller,
                }
            elif type_code in ("10505", "10505a"):
                details = {
                    "code": code, "number": number, "date": date, "time": value("Time"),
                    "station_geton": value("StationGeton"), "station_getoff": value("StationGetoff"),
                    "total": total, "name": value("UserName"), "user_id": value("UserId"),
                    "buyer": buyer, "seller": seller,
                }
                if type_code == "10505a":
                    details["city"] = value("City")
            elif type_code == "10506":
                details = {
                    "date": date, "insurance": value("Insurance"), "fare": value("Fare"),
                    "user_name": value("UserName"), "tax": tax,
                    "fuel_surcharge": value("FuelSurcharge"),
                    "agentcode": value("AgentCode"), "number": number, "total": total,
                    "user_id": value("UserId"), "check_code": check_code,
                    "issue_by": value("IssueBy"),
                    "caac_development_fund": value("CaacDevelopmentFund"),
                    "buyer": buyer, "seller": seller,
                }
            elif type_code == "10507":
                details = {
                    "code": code, "number": number, "date": date, "time": value("Time"),
                    "entrance": value("Entrance"), "exit": value("Exit"),
                    "total": total, "highway_flag": value("HighwayFlag"),
                    # 票面“车型：一客”→车类（ri_cartype）；插件映射缺该列时忽略
                    "cartype": value("CarType"),
                    "buyer": buyer, "seller": seller,
                }
            elif type_code == "20105":
                details = {
                    "title": value("Title") or item_names, "date": date,
                    "date_start": value("DateStart"), "date_end": value("DateEnd"),
                    "total": total, "phone": value("Phone"),
                    "buyer": buyer, "seller": seller,
                    # 插件按明细表(lexmisciv_didiinvoicedetail)处理时需 items 列表；
                    # 缺失可能导致后端 NPE → success=false 且无 msg（2026-11-25）
                    "items": invoice_items if isinstance(invoice_items, list) else [],
                }
            else:
                details = vat_details

            # 非增值税票种统一补 items 数组：插件后端转明细(ddi_/ri_/tt_ 等)时按列表处理，
            # 缺失会 NPE → REST 返回 {success:false, msg:""}，前端显示“调用接口失败”（2026-11-25 定位）
            if type_code not in ("10100", "10101", "10102", "10103", "10107", "10108") and "items" not in details:
                details["items"] = invoice_items if isinstance(invoice_items, list) else []

            # 插件 APIFieldMapping 对不同票种分别用大写（im/tt/xt/pt/vi/uv）与小写（pri/si/bi/ri/ddi）
            # 两种键名，这里统一补一份别名，避免票种字段因键名大小写而落空（2026-11-25）
            for _k, _v in list(details.items()):
                _alias = _DETAIL_ALIAS.get(_k)
                if _alias and _alias not in details:
                    details[_alias] = _v
            for _alias, _v in _TYPE_ALIAS.get(type_code, {}).items():
                _src = details.get(_v)
                if _src not in (None, "") and _alias not in details:
                    details[_alias] = _src
            for _row in (details.get("items") or []):
                if isinstance(_row, dict):
                    if type_code in ("10100", "10101", "10102", "10103", "10107", "10108"):
                        _row["tax_rate"] = _rate_to_decimal(_row.get("tax_rate"))
                    for _k, _v in list(_row.items()):
                        _alias = _ITEM_ALIAS.get(_k)
                        if _alias and _alias not in _row:
                            _row[_alias] = _v

            item.clear()
            item["type"] = type_code
            item["details"] = details
    except Exception:
        log.exception("normalize OCR body failed")
    return body


@app.get("/healthz")
def healthz():
    return {"status": "ok", "service": "invoice-ocr"}


@app.post("/v1/item/get_multiple_items_info")
async def get_multiple_items_info(request: Request):
    started = time.time()
    payload = await _read_request_payload(request)
    image_bytes = _extract_image_from_payload(payload)
    try:
        body = recognize(image_bytes)
    except Exception as e:
        log.exception("ocr failed")
        raise HTTPException(status_code=500, detail="ocr failed: %s" % e)
    log.info("request done in %.2fs", time.time() - started)
    return _public_result(_normalize_glority_body(body))


@app.post("/v1/item/get_item_info")
async def get_item_info(request: Request):
    payload = await _read_request_payload(request)
    image_bytes = _extract_image_from_payload(payload)
    try:
        body = recognize(image_bytes)
    except Exception as e:
        log.exception("ocr failed")
        raise HTTPException(status_code=500, detail="ocr failed: %s" % e)
    return _public_result(_normalize_glority_body(body))


def _psb_envelope(item: dict) -> dict:
    """把 OCR 结果包装成 PSB /pdf 的响应结构（analysisPDF 消费）。"""
    type_code = str(item.get("type") or "")
    category_code = str(item.get("InvoiceCategoryCode") or "10")
    data = dict(item)
    data["InvoiceFileIdentity"] = 1
    data["InvoiceCategoryCode"] = category_code
    data["InvoiceCategoryName"] = _CATEGORY_NAMES.get(type_code, "电子发票")
    products = []
    if item.get("BuyContent") or item.get("TotalPrice"):
        products.append({
            "Name": item.get("BuyContent", ""),
            "Amount": item.get("TotalPrice", ""),
            "TaxRate": item.get("Taxrate", ""),
            "TaxPrice": item.get("TotalTaxPrice", ""),
            "SpecModel": "",
            "MeasureUnit": "",
            "Qty": "1",
            "Price": item.get("TotalPrice", ""),
        })
    data["InvoiceProducts"] = products
    data["InvoiceValidate"] = "1"
    # 本地 OCR 不做票税宝验真：ValidateCode 留空，由插件按 mc_tosystem 策略处理
    data["ValidateCode"] = ""
    data["ValidateMessage"] = "本地 OCR 识别，未连接票税宝验真"
    return {"status": "0", "message": "success",
            "data": {"ResCode": "1000", "Msg": "success", "Data": data}}


@app.post("/api/psb/pdf")
def psb_pdf(req: PsbPdfRequest):
    """替代云端 PSB /pdf：本地 OCR + PSB 兼容响应。"""
    if not req.base64File:
        raise HTTPException(status_code=400, detail="base64File is required")
    try:
        image_bytes = decode_image_data(req.base64File)
    except Exception as e:
        raise HTTPException(status_code=400, detail="invalid base64File: %s" % e)
    try:
        body = recognize(image_bytes)
    except Exception as e:
        log.exception("psb pdf ocr failed")
        raise HTTPException(status_code=500, detail="ocr failed: %s" % e)
    items = body.get("response", {}).get("data", {}).get("identify_results", [])
    if not items:
        return {"status": "1", "message": "文件未识别出数据，请检查！"}
    return _psb_envelope(items[0])


@app.post("/debug/ocr")
async def debug_ocr(req: OcrRequest):
    # 必须走事件循环（与主路径一致）串行调用 Paddle 引擎——引擎非线程安全
    image_bytes = _extract_image(req)
    body = recognize(image_bytes)
    return _public_result(body, include_text=True)