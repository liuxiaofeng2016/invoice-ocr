# -*- coding: utf-8 -*-
import unittest

from app.extract import (
    Line,
    detect_type,
    _extract_train,
    _extract_plane,
    _extract_taxi,
    _extract_toll,
    _extract_vehicle,
    _extract_used_vehicle,
    _extract_quota,
    _extract_itinerary,
    _extract_bus_items,
    _extract_vat,
)
from app.main import _normalize_glority_body


def details_of(extractor, text):
    item = extractor(text, [])
    body = {"response": {"data": {"identify_results": [item]}}}
    return _normalize_glority_body(body)["response"]["data"]["identify_results"][0]["details"]


class DetectTypeTest(unittest.TestCase):
    def test_plugin_type_codes(self):
        cases = {
            "10105": "二手车销售统一发票 发票代码 123456789012 发票号码 12345678",
            "10104": "机动车销售统一发票 发票代码 123456789012 发票号码 12345678",
            "10506": "航空运输电子客票行程单 旅客姓名 张三 票价 1000.00",
            "10503": "铁路电子客票 车次 G1234 票价 500.00",
            "10500": "出租车发票 发票代码 123456789012 发票号码 12345678",
            "10505": "山东省汽车客运补充发票 发票代码 137011994062 发票号码 41373871",
            "10507": "过路过桥费发票 入口 北京 出口 天津 金额 50.00",
            "10108": "通行费电子普通发票 价税合计 100.00 税率 3%",
            "10200": "定额发票 发票代码 123456789012 发票号码 12345678",
            "10107": "增值税电子专用发票 价税合计 100.00",
            "10100": "增值税专用发票 价税合计 100.00",
            "10102": "增值税电子普通发票 价税合计 100.00",
            "10101": "增值税普通发票 价税合计 100.00",
            "10103": "增值税普通发票（卷票） 价税合计 100.00",
            "10400": "通用机打发票 发票代码 123456789012 发票号码 12345678",
            "20105": "滴滴出行行程单 合计 50.00 手机号 13800138000",
        }
        for expected, text in cases.items():
            self.assertEqual(expected, detect_type(text), text)


class ExtractorTest(unittest.TestCase):
    def test_train(self):
        details = details_of(
            _extract_train,
            "铁路电子客票 发票代码 123456789012 票号 12345678 车次 G1234 "
            "乘车日期 2026年01月02日 开车时间 08:30 座位号 05A "
            "出发站 北京南 到达站 上海虹桥 旅客姓名 张三 "
            "身份证号 110101199001011234 票价 553.00",
        )
        self.assertEqual("G1234", details["train_number"])
        self.assertEqual("北京南", details["station_geton"])
        self.assertEqual("上海虹桥", details["station_getoff"])
        self.assertEqual("553.00", details["total"])

    def test_plane(self):
        details = details_of(
            _extract_plane,
            "航空运输电子客票行程单 电子客票号码 1234567890 "
            "填开日期 2026年01月02日 旅客姓名 李四 "
            "身份证号 110101199001011234 票价 1000.00 "
            "民航发展基金 50.00 燃油附加费 30.00 合计 1080.00",
        )
        self.assertEqual("1234567890", details["number"])
        self.assertEqual("李四", details["user_name"])
        self.assertEqual("1080.00", details["total"])

    def test_taxi(self):
        details = details_of(
            _extract_taxi,
            "出租车发票 发票代码 123456789012 发票号码 12345678 "
            "日期 2026年01月02日 上车时间 08:30 下车时间 08:50 "
            "里程 12.5 金额 35.00 车牌号 京A12345 附加费 1.00",
        )
        self.assertEqual("京A12345", details["license_plate"])
        self.assertEqual("35.00", details["total"])

    def test_toll(self):
        details = details_of(
            _extract_toll,
            "过路过桥费发票 发票代码 123456789012 发票号码 12345678 "
            "日期 2026年01月02日 时间 09:30 入口 北京 出口 天津 金额 50.00",
        )
        self.assertEqual("北京", details["entrance"])
        self.assertEqual("天津", details["exit"])
        self.assertEqual("50.00", details["total"])

    def test_vehicle(self):
        details = details_of(
            _extract_vehicle,
            "机动车销售统一发票 发票代码 123456789012 发票号码 12345678 "
            "开票日期 2026年01月02日 价税合计 100000.00 税额 11504.42 "
            "金额 88495.58 销售方名称 某汽车公司 "
            "销售方纳税人识别号 91320000123456789X 购买方名称 某公司 "
            "购买方纳税人识别号 91320000987654321X 车辆类型 小型轿车 "
            "厂牌型号 某某牌A1 发动机号码 EN123456 "
            "车辆识别代号 VIN123456789012345 开票人 王五",
        )
        self.assertEqual("小型轿车", details["car_type"])
        self.assertEqual("EN123456", details["car_engine_code"])
        self.assertEqual("100000.00", details["total"])

    def test_used_vehicle(self):
        details = details_of(
            _extract_used_vehicle,
            "二手车销售统一发票 发票代码 123456789012 发票号码 12345678 "
            "开票日期 2026年01月02日 价税合计 50000.00 "
            "销售方名称 某二手车公司 销售方纳税人识别号 91320000123456789X "
            "购买方名称 某公司 购买方纳税人识别号 91320000987654321X "
            "车辆类型 小型轿车 厂牌型号 某某牌A1 车牌号 京A12345 "
            "登记证号 123456 开票人 王五",
        )
        self.assertEqual("某二手车公司", details["seller"])
        self.assertEqual("京A12345", details["license_plate"])
        self.assertEqual("50000.00", details["total"])

    def test_quota(self):
        items = _extract_quota(
            "定额发票 发票代码 123456789012 发票号码 12345678 金额 100.00",
            [Line("定额发票 发票代码 123456789012 发票号码 12345678 金额 100.00",
                  10, 10, 600, 30)],
        )
        self.assertEqual(1, len(items))
        details = _normalize_glority_body(
            {"response": {"data": {"identify_results": items}}}
        )["response"]["data"]["identify_results"][0]["details"]
        self.assertEqual("12345678", details["number"])
        self.assertEqual("100.00", details["total"])

    def test_quota_multi_and_cn_amount(self):
        lines = [
            Line("湖南通用定额发票 发票代码：143002234620 发票号码：08077780", 10, 10, 600, 30),
            Line("壹佰元整", 10, 40, 200, 60),
            Line("湖南通用定额发票 发票代码：143002234620 发票号码：07380857", 10, 70, 600, 90),
            Line("贰拾元整", 10, 100, 200, 130),
        ]
        items = _extract_quota("x", lines)
        self.assertEqual(2, len(items))
        self.assertEqual({"08077780", "07380857"}, {it["InvoiceNumber"] for it in items})
        self.assertEqual({"100.00", "20.00"}, {it["Amount"] for it in items})

    def test_itinerary(self):
        details = details_of(
            _extract_itinerary,
            "滴滴出行行程单 合计 50.00 手机号 13800138000 "
            "开始日期 2026年01月02日 结束日期 2026年01月02日",
        )
        self.assertEqual("50.00", details["total"])
        self.assertEqual("13800138000", details["phone"])

    def test_bus_multi(self):
        text = (
            "山东省汽车客运补充发票 发票代码 137011994062 "
            "发票号码 41373871 旅客报销用 发票号码 41373870"
        )
        self.assertEqual("10505", detect_type(text))
        items = _extract_bus_items(text, [])
        self.assertEqual(2, len(items))
        self.assertEqual({"41373871", "41373870"}, {x["InvoiceNumber"] for x in items})

    def test_vat_toll_row_dates_not_qty(self):
        # 通行费 VAT（OCR 路径）：明细列是 车牌号/车辆类型/通行日期起止，没有 数量/单价/单位
        lines = [
            Line("项目名称 车牌号 车辆类型 通行日期起 通行日期止 金额 税率/征收率 税额",
                 20, 100, 900, 115),
            Line("*运输服务*客运服务", 20, 130, 200, 145),
            Line("沪A12345", 210, 130, 280, 145),
            Line("客车", 290, 130, 320, 145),
            Line("2026-09-24 2026-09-24", 330, 130, 500, 145),
            Line("21.21", 510, 130, 560, 145),
            Line("3%", 590, 130, 615, 145),
            Line("0.64", 650, 130, 690, 145),
        ]
        res = _extract_vat("\n".join(l.text for l in lines), lines, "10108")
        row = res["InvoicesDetail"][0]
        self.assertEqual("21.21", row["total"])
        self.assertEqual("0.64", row["tax"])
        self.assertEqual("3%", row["tax_rate"])
        self.assertEqual("", row["quantity"])
        self.assertEqual("", row["price"])
        self.assertEqual("", row["unit"])

    def test_vat_fuel_row_keeps_qty_price_unit(self):
        # 成品油 VAT（OCR 路径）：有 数量/单价/单位 列，高精度数量单价保留原样
        lines = [
            Line("项目名称 规格型号 单 位 数 量 单 价 金额 税率/征收率 税额",
                 20, 100, 900, 115),
            Line("*汽油*92号车用汽油VIB", 20, 130, 260, 145),
            Line("升", 300, 130, 325, 145),
            Line("117.962466487936", 340, 130, 470, 145),
            Line("6.6017699115044", 480, 130, 560, 145),
            Line("778.76", 570, 130, 620, 145),
            Line("13%", 630, 130, 660, 145),
            Line("101.24", 700, 130, 750, 145),
        ]
        res = _extract_vat("\n".join(l.text for l in lines), lines, "10108")
        row = res["InvoicesDetail"][0]
        self.assertEqual("778.76", row["total"])
        self.assertEqual("101.24", row["tax"])
        self.assertEqual("13%", row["tax_rate"])
        self.assertEqual("升", row["unit"])
        self.assertEqual("117.962466487936", row["quantity"])
        self.assertEqual("6.6017699115044", row["price"])


if __name__ == "__main__":
    unittest.main()