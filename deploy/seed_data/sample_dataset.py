"""Frozen synthetic A-share scenarios. Tickers identify real issuers; figures,
ratings, contracts, disclosures and page numbers are fictional teaching data.

Amounts are decimal strings in CNY 100 million. Flows are year to date and
balance sheet entries are period-end balances. None denotes non-applicability.
"""

from decimal import ROUND_HALF_UP, Decimal
from typing import NamedTuple

D = Decimal
SOURCE = "synthetic_fixture_v1"


class Issuer(NamedTuple):
    code: str
    name: str
    industry: str
    group: str
    sales_2022: int  # Fixture scale in CNY 100M, not a historical observation.
    growth_bps: int
    margin_bps: int
    business: str


# Assign company membership explicitly, before constructing any years or chunks.
TRAIN_ISSUERS = [
    Issuer("300750", "宁德时代", "电力设备", "新能源", 2980, 820, 960, "动力电池方形电芯产线"),
    Issuer("601012", "隆基绿能", "电力设备", "新能源", 1150, -420, 720, "高效单晶硅片切片线"),
    Issuer("300274", "阳光电源", "电力设备", "新能源", 385, 1250, 930, "组串式逆变器交付"),
    Issuer("600036", "招商银行", "银行", "银行", 3190, 180, 3720, "零售活期存款与财富代销"),
    Issuer("601166", "兴业银行", "银行", "银行", 2210, 110, 3410, "绿色融资与同业业务"),
    Issuer("000001", "平安银行", "银行", "银行", 1640, -140, 2520, "零售消费贷与汽车金融"),
    Issuer("600276", "恒瑞医药", "医药生物", "医药", 235, 760, 1720, "创新药制剂产业化"),
    Issuer("300760", "迈瑞医疗", "医药生物", "医药", 291, 840, 3020, "体外诊断仪器与试剂"),
    Issuer("600436", "片仔癀", "医药生物", "医药", 84, 540, 2360, "中成药配方原料储备"),
    Issuer("600519", "贵州茅台", "食品饮料", "消费", 1230, 870, 4860, "基酒储存与勾调能力"),
    Issuer("000858", "五粮液", "食品饮料", "消费", 713, 620, 3560, "浓香型白酒渠道配额"),
    Issuer("600887", "伊利股份", "食品饮料", "消费", 1160, 210, 710, "常温乳品冷链及奶源采购"),
    Issuer("603501", "韦尔股份", "电子", "半导体", 207, 730, 320, "车规级图像传感器验证"),
    Issuer("688981", "中芯国际", "电子", "半导体", 469, 960, 1090, "晶圆代工成熟制程"),
    Issuer("002371", "北方华创", "电子", "半导体", 154, 1380, 1610, "刻蚀和薄膜沉积设备"),
    Issuer("600031", "三一重工", "机械设备", "高端制造", 796, 370, 630, "电动挖掘机与海外备件"),
    Issuer("601100", "恒立液压", "机械设备", "高端制造", 86, 680, 2280, "高压液压泵阀加工"),
    Issuer("300124", "汇川技术", "机械设备", "高端制造", 223, 1050, 1480, "工业伺服驱动与控制器"),
    Issuer("002594", "比亚迪", "汽车", "新能源", 4030, 1490, 410, "插混整车平台的柔性装配"),
    Issuer("600809", "山西汾酒", "食品饮料", "消费", 254, 1030, 2860, "清香型白酒跨省经销"),
]
BLIND_ISSUERS = [
    Issuer("300014", "亿纬锂能", "电力设备", "新能源", 342, 930, 720, "储能电芯模组制造"),
    Issuer("600438", "通威股份", "电力设备", "新能源", 1330, -310, 860, "高纯晶硅与电池片生产"),
    Issuer("601398", "工商银行", "银行", "银行", 8820, 90, 3760, "大型基建项目融资"),
    Issuer("600919", "江苏银行", "银行", "银行", 692, 520, 3520, "制造业中小企业授信"),
    Issuer("000538", "云南白药", "医药生物", "医药", 348, 380, 910, "中药饮片采购与制剂"),
    Issuer("000568", "泸州老窖", "食品饮料", "消费", 239, 780, 3910, "浓香原酒窖藏管理"),
    Issuer("603288", "海天味业", "食品饮料", "消费", 247, 330, 2250, "调味品发酵与灌装"),
    Issuer("688012", "中微公司", "电子", "半导体", 47, 1680, 2420, "等离子体刻蚀设备"),
    Issuer("603986", "兆易创新", "电子", "半导体", 79, 540, 1470, "存储芯片与微控制器"),
    Issuer("000157", "中联重科", "机械设备", "高端制造", 402, 460, 680, "起重机械与高空作业平台"),
]


class Sector(NamedTuple):
    assets_to_sales: str
    leverage: str
    capex_to_sales: str
    operations: str
    investment: str
    risk: str


SECTORS = {
    "新能源": Sector(
        "1.56",
        ".63",
        ".142",
        "主材价格按月重定价，客户验收进度影响合同资产转为应收款的时点。",
        "新产线分段试生产；达到预定可使用状态的生产线从在建工程转固，折旧自次月起计提。",
        "若产能利用率连续下滑，管理层将复核设备减值并延后下一阶段扩产付款。",
    ),
    "银行": Sector(
        "49.6",
        ".918",
        ".023",
        "贷款重定价快于存款到期重定价，净息差承压；增加结算性活期存款以缓解负债成本。",
        "资本开支用于核心账务系统与容灾机房，贷款投放和同业拆借不计入购建长期资产支出。",
        "同业负债到期集中时需检视流动性覆盖率、优质流动性资产和可用抵押品。",
    ),
    "医药": Sector(
        "1.91",
        ".35",
        ".081",
        "医院准入及医保谈判影响结算周期，销售端按渠道分别跟踪应收账款账龄。",
        "生产线须经验证后投入商业运行，达到预定用途前的试制品与固定资产分项核算。",
        "集中带量采购降价、核心管线试验延期均可能影响现金回收和库存可变现净值。",
    ),
    "消费": Sector(
        "1.42",
        ".37",
        ".054",
        "经销回款随旺季备货而集中，合同负债释放与终端动销按月交叉核验。",
        "分期改造仓储、包装及追溯系统；设备验收后转固，备货采购计入经营现金流。",
        "渠道库存超过周转目标可能引发去库存及促销返利，需跟踪预收款退回。",
    ),
    "半导体": Sector(
        "2.75",
        ".42",
        ".204",
        "新品验证周期长于原计划，订单向量产转换的进度取决于客户良率与生产排程。",
        "扩产设备按交货、安装、验收分段付款，部分关键设备尚未转固，仍列在建工程。",
        "若订单取消，专用设备再利用率偏低；库龄超过一年的物料需逐项测试跌价。",
    ),
    "高端制造": Sector(
        "1.72",
        ".52",
        ".097",
        "验收前的项目按履约义务跟踪，工程回款集中于验收节点，票据结算增加在途资金。",
        "智能加工单元及测试台架按完工进度支出，技改停线会短期压缩现有产能。",
        "终端项目延期会同时拉长存货和应收账款周转，向经销商提供的回购承诺单列监测。",
    ),
}

COMPANIES: list[dict] = []
FINANCIAL_STATEMENTS: list[dict] = []
CREDIT_FACILITIES: list[dict] = []
DOC_CHUNKS: list[dict] = []


def _amount(value: Decimal) -> str:
    return format(value.quantize(D(".0001"), rounding=ROUND_HALF_UP), "f")


def _statement(issuer: Issuer, idx: int, year: int, period: str, scope: str) -> dict:
    sector = SECTORS[issuer.group]
    years = year - 2022
    fraction = {"Q1": D(".25"), "H1": D(".5"), "Q3": D(".75"), "FY": D(1)}[period]
    parent = scope == "parent"
    scale = D(".52") + D(idx % 7) / 100 if parent else D(1)
    base = D(issuer.sales_2022) * (1 + D(issuer.growth_bps) / 10_000) ** years * scale
    sales = base * fraction * (1 - (1 - fraction) * D(".12"))
    profit_margin = D(issuer.margin_bps) / 10_000
    if issuer.code in {"601012", "600438"} and year == 2024:
        profit_margin = D("-.065")  # Sector downturn, with a negative comparison base.
    profit = sales * profit_margin
    assets = base * D(sector.assets_to_sales) * (1 - (1 - fraction) * D(".045"))
    leverage = D(sector.leverage) + D(idx % 3) / 1000
    liabilities = assets * leverage
    bank = issuer.group == "银行"
    capex = base * D(sector.capex_to_sales) * fraction * (1 + D((idx + years) % 5) / 20)
    cash_flow = profit + sales * D(".044") - base * (1 - fraction) * D(".037")
    if bank:
        # Financing deposits and loan disbursements are operating flows for banks.
        cash_flow = assets * D((idx + years) % 7 - 3) * D(".002") * fraction
    return {
        "id": len(FINANCIAL_STATEMENTS) + 1,
        "stock_code": issuer.code,
        "report_year": year,
        "report_period": period,
        "scope": scope,
        "currency": "CNY",
        "unit": "CNY_100M",
        "revenue": _amount(sales),
        "net_profit_parent": None if parent else _amount(profit),
        "operating_cash_flow": _amount(cash_flow),
        "capex": _amount(capex),
        "total_assets": _amount(assets),
        "total_liabilities": _amount(liabilities),
        "current_assets": None if bank else _amount(assets * D(".51")),
        "current_liabilities": None if bank else _amount(liabilities * D(".68")),
        "cash_and_equiv": _amount(assets * (D(".078") if bank else D(".137"))),
        "short_term_debt": None if bank else _amount(liabilities * D(".24")),
        "roe_weighted": _amount(100 * profit / ((assets - liabilities) * D(".976"))),
    }


def _facility(issuer: Issuer, idx: int) -> dict:
    amount = D(issuer.sales_2022) * (D(".0038") + D(idx % 5) / 1000)
    kinds = ("流动资金贷款", "银行承兑汇票", "项目融资", "供应链融资", "债券投资")
    return {
        "facility_id": idx,
        "stock_code": issuer.code,
        "source_key": f"DEMO-FAC-{idx:03d}",
        "facility_type": "同业授信" if issuer.group == "银行" else kinds[idx % len(kinds)],
        "approved_limit": _amount(amount),
        "used_exposure": _amount(amount * D(42 + (idx * 7) % 55) / 100),
        "maturity_date": f"{2026 + idx % 3}-{7 + idx % 6:02d}-{10 + idx % 17:02d}",
        "risk_classification": "关注" if idx % 6 == 2 else "正常",
    }


def _chunks(issuer: Issuer, idx: int, statements: dict, facility: dict) -> None:
    sector = SECTORS[issuer.group]
    annual = statements[2025, "FY", "consolidated"]
    half = statements[2025, "H1", "consolidated"]
    prior = statements[2024, "FY", "consolidated"]
    fcf = _amount(D(annual["operating_cash_flow"]) - D(annual["capex"]))
    coverage = (
        "同业授信续作须检查流动性覆盖率及优质流动性资产缺口。"
        if issuer.group == "银行"
        else "授信条款约定，新增对外担保或抵押核心设备须事先取得贷款人书面同意。"
    )
    excerpts = [
        (
            2024,
            "FY",
            "年报",
            "管理层讨论与分析",
            "consolidated",
            f"本年合并营业收入{prior['revenue']}亿元。{issuer.business}是本期经营复盘重点。{sector.operations}",
        ),
        (
            2025,
            "H1",
            "季报",
            "上半年资金安排与资本开支",
            "consolidated",
            f"截至六月末合并口径累计资本开支{half['capex']}亿元。{sector.investment}"
            "已批准但尚未支付的合同承诺未并入现金支出。",
        ),
        (
            2025,
            "FY",
            "年报",
            "管理层讨论与分析：投资与现金流",
            "consolidated",
            f"围绕{issuer.business}的投资计划，全年合并经营活动现金流净额{annual['operating_cash_flow']}亿元，"
            f"资本开支{annual['capex']}亿元，经营现金流与资本开支剪刀差为{fcf}亿元。{sector.investment}",
        ),
        (
            2025,
            "FY",
            "评级报告",
            "债务契约与到期安排",
            "consolidated",
            f"已获{facility['facility_type']}额度{facility['approved_limit']}亿元，余额"
            f"{facility['used_exposure']}亿元，到期日为{facility['maturity_date']}。{coverage}"
            "该额度为单一匿名授信行记录，不代表公司全部融资。",
        ),
        (
            2025,
            "Q3",
            "季报",
            "风险披露与敏感性分析",
            "consolidated",
            f"三季度围绕{issuer.business}开展压力测试。{sector.risk}本节比较前三季度累计数据，"
            "核对单季增量时应扣除同口径半年度发生额。",
        ),
    ]
    if (2025, "FY", "parent") in statements:
        parent = statements[2025, "FY", "parent"]
        excerpts.append(
            (
                2025,
                "FY",
                "年报",
                "母公司财务报表附注",
                "parent",
                f"母公司本部全年营业收入{parent['revenue']}亿元，货币资金"
                f"{parent['cash_and_equiv']}亿元。此处范围仅为上市法人，"
                "与含控股子公司的合并报表存在口径差异。",
            )
        )
    for page, (year, period, kind, section, scope, excerpt) in enumerate(excerpts, start=12):
        DOC_CHUNKS.append(
            {
                "chunk_id": len(DOC_CHUNKS) + 1,
                "stock_code": issuer.code,
                "company_name": issuer.name,
                "doc_type": kind,
                "report_year": year,
                "report_period": period,
                "scope": scope,
                "section_title": section,
                "page_no": page + idx,
                "content": f"【模拟披露】{issuer.name}。{excerpt}",
                "source": SOURCE,
            }
        )


def _populate(issuers: list[Issuer], split: str) -> None:
    for issuer in issuers:
        idx = len(COMPANIES) + 1
        COMPANIES.append(
            {
                "company_id": idx,
                "stock_code": issuer.code,
                "company_name": issuer.name,
                "industry_sw1": issuer.industry,
                "industry_group": issuer.group,
                "credit_rating": ("AAA", "AA+", "AA", "AA+")[idx % 4],
                "split": split,
                "updated_at": "2026-04-30T16:00:00+08:00",
            }
        )
        statements = {}
        for year in range(2022, 2026):
            for period in ("Q1", "H1", "Q3", "FY"):
                scopes = ["consolidated"]
                if idx % 4 == 1 and period in {"H1", "FY"}:
                    scopes.append("parent")
                for scope in scopes:
                    row = _statement(issuer, idx, year, period, scope)
                    FINANCIAL_STATEMENTS.append(row)
                    statements[year, period, scope] = row
        facility = _facility(issuer, idx)
        CREDIT_FACILITIES.append(facility)
        _chunks(issuer, idx, statements, facility)


_populate(TRAIN_ISSUERS, split="train_pool")
_populate(BLIND_ISSUERS, split="blind_test_pool")
