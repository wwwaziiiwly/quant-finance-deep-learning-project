日频数据集：US
范围：2020-01-01—2025-12-31；20 个预先固定的代表性标的，30,160 行。
来源：Nasdaq.com
网站：https://www.nasdaq.com/market-activity/stocks
接口：https://api.nasdaq.com/api/quote/{symbol}/historical?assetclass=stocks&fromdate=2020-01-01&todate=2025-12-31&limit=5000
价格口径：主 OHLCV 采用 Nasdaq 网站发布口径。AAPL 2020-01-02 close=75.0875，观察到拆股重述；未验证全部公司行动，未自行重建不复权价或现金分红总回报，adj_* 留空。2023-06-05 七条高低价范围经腾讯前复权序列的开盘价=极值关系核验后，将 Nasdaq 自身开盘价纳入高低范围，见 corrections.csv。未跨源替换绝对价格。

文件
daily.parquet：推荐用于 Python / 数据研究，日期为 date32，时间戳有 UTC 时区。
daily.csv：与 Parquet 相同的长表，UTF-8 BOM，空白为缺失值，非零。
instruments.csv：完整标的列表与单位/价格口径。
calendar.csv：本市场计划开收盘时间，包含美股提前收盘。
coverage.csv：每标的覆盖、停牌与缺失日期清单。
schema.json：全部字段、单位和精确定义。
quality_report.json：完整性与数值校验结果。
source_responses/：上游原始字段与请求参数、采集时间；JSON 包含采集元数据封装。
corrections.csv（仅美股）：7条范围校正的原值、新值、规则和第二来源核验，原始源响应仍完整保留。
manifest.json：采集版本、来源、限制、文件 SHA-256。
download.py：重下所用脚本；依赖 requirements.txt。示例：
  python download.py --market us --work-dir ./download_work

使用
import pandas as pd
df = pd.read_parquet("daily.parquet")
# 读取 CSV 时请显式指定 instrument/symbol 为字符串。
df = pd.read_csv("daily.csv", dtype={"instrument":str,"symbol":str})
# 下载脚本只取得源响应，已交付的 daily.* 完成了类型、时区与字段转换。

标准化与研究边界
1. 三份表共用同一列顺序和逻辑字段类型；统一字段与时间格式，保留上游价格语义。
2. CN 主 OHLC 为不复权，adj_* 为前复权；US 保留 Nasdaq 网站口径（存在拆股重述），没有伪造复权因子；币市无股票复权。不同市场的 close 收益不可直接当作统一现金分红总回报。
3. volume 是数量，turnover 是报价货币金额；币市报价币 USDT 与 USD 分开。US 未提供成交额，留空。
4. 采用本地交易日；进行跨市场拼接时按 bar_close_utc 及实际可得时点对齐，不能仅按同一日期连接。计划收盘时间不代表供应商已发布数据。
5. A股停牌行按上游保留，并标记 suspended 和 is_tradable=False；成交量空值仍为空。不填造休市行情，不把接口失败填成零。本批缺失/重复/价格校验见报告。
6. 这是人工固定的便利样本，侧重行业/常见标的覆盖，没有随机抽样或历史成分股规则。包含存续选择偏差，不代表全市场或无幸存者偏差样本。
7. 历史数据为采集当日可见的供应商快照，未声称 point-in-time 原始版本；免费公开获取不等于获得公开再分发或商业授权。
8. 美股 calendar.csv 使用 XNYS 日历，适用于本批常规美国股票交易时段；不包含盘前盘后。A股日线包含上午与下午时段。
9. 本包只包含实际行情与质量报告，没有使用生成数据补充下载缺口。美股7条原始高低范围未纳入开盘价，已用腾讯对应日“开盘=极值”的关系交叉核验，按统一OHLC定义将 Nasdaq 实际开盘价纳入范围。此为有审计的范围重整，未用跨源复权价格替换 Nasdaq 绝对价格。

校验结果
交易日期缺失总数：0
意外交易日期总数：0
重复键：0
核心数值异常：0
