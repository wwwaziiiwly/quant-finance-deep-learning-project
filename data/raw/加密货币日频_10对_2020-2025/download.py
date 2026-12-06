"""Download public daily data. Does not replace errors with fabricated rows.
Usage: python download.py --market cn|us|crypto --work-dir ./download_work
Needs: requests, pandas, baostock (CN only).
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse, hashlib, json, socket, time
import pandas as pd
import requests

START, END = "2020-01-01", "2025-12-31"
CN = {
 "sh.600519":("贵州茅台","consumer_staples"),"sh.600036":("招商银行","financials"),
 "sh.601318":("中国平安","financials"),"sh.600900":("长江电力","utilities"),
 "sh.601088":("中国神华","energy"),"sh.600276":("恒瑞医药","health_care"),
 "sh.600030":("中信证券","financials"),"sh.600000":("浦发银行","financials"),
 "sh.600104":("上汽集团","consumer_discretionary"),"sh.600585":("海螺水泥","materials"),
 "sz.000001":("平安银行","financials"),"sz.000002":("万科A","real_estate"),
 "sz.000333":("美的集团","consumer_discretionary"),"sz.000651":("格力电器","consumer_discretionary"),
 "sz.000858":("五粮液","consumer_staples"),"sz.002415":("海康威视","information_technology"),
 "sz.002594":("比亚迪","consumer_discretionary"),"sz.300059":("东方财富","financials"),
 "sz.300750":("宁德时代","industrials"),"sh.601012":("隆基绿能","information_technology"),
}
US = {
 "AAPL":("Apple","XNAS"),"MSFT":("Microsoft","XNAS"),"AMZN":("Amazon","XNAS"),
 "GOOGL":("Alphabet Class A","XNAS"),"META":("Meta Platforms","XNAS"),
 "NVDA":("NVIDIA","XNAS"),"TSLA":("Tesla","XNAS"),"JPM":("JPMorgan Chase","XNYS"),
 "BAC":("Bank of America","XNYS"),"V":("Visa","XNYS"),"WMT":("Walmart","XNAS"),
 "COST":("Costco","XNAS"),"XOM":("Exxon Mobil","XNYS"),"CVX":("Chevron","XNYS"),
 "JNJ":("Johnson & Johnson","XNYS"),"UNH":("UnitedHealth","XNYS"),
 "PG":("Procter & Gamble","XNYS"),"KO":("Coca-Cola","XNYS"),
 "CAT":("Caterpillar","XNYS"),"DIS":("Walt Disney","XNYS"),
}
CRYPTO = ("BTC","ETH","BNB","XRP","ADA","LTC","BCH","LINK","XLM","TRX")

def utcnow():
    return datetime.now(timezone.utc).isoformat()

def save_json(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, ensure_ascii=False, separators=(",",":")),encoding="utf-8")

def get_json(url, params, output):
    if output.exists():
        obj=json.loads(output.read_text())
        return obj["data"]
    for attempt in range(4):
        try:
            r=requests.get(url,params=params,headers={
                "User-Agent":"Mozilla/5.0",
                "Accept":"application/json, text/plain, */*",
                "Origin":"https://www.nasdaq.com" if "nasdaq" in url else "https://www.binance.com",
            },timeout=30)
            r.raise_for_status()
            body=r.json()
            save_json(output,{"url":r.url,"downloaded_at_utc":utcnow(),"data":body})
            return body
        except (ValueError,requests.RequestException):
            if attempt==3:raise
            time.sleep(2**attempt)

def fetch_cn(root):
    import baostock as bs
    socket.setdefaulttimeout(30)
    def rows(rs):
        if rs.error_code!="0":raise RuntimeError(f"BaoStock {rs.error_code}: {rs.error_msg}")
        # Iterate pages directly: BaoStock 0.9.4 get_data() still calls the
        # removed pandas.DataFrame.append on multi-page responses.
        values=[]
        while rs.error_code=="0" and rs.next():
            values.append(rs.get_row_data())
        if rs.error_code!="0":raise RuntimeError(rs.error_msg)
        df=pd.DataFrame(values,columns=rs.fields)
        if df.empty:raise ValueError("BaoStock returned zero records")
        return df
    lg=bs.login()
    if lg.error_code!="0":raise RuntimeError(lg.error_msg)
    try:
        file=root/"raw"/"calendar.csv"
        if not file.exists():
            df=rows(bs.query_trade_dates(start_date=START,end_date=END))
            df.to_csv(file,index=False)
        for code in CN:
            for flag in ("3","2"):
                dest=root/"raw"/f"{code}_adjust{flag}.json"
                if dest.exists():continue
                fields="date,code,open,high,low,close,preclose,volume,amount,adjustflag,turn,tradestatus,pctChg,isST"
                rs=bs.query_history_k_data_plus(code,fields,start_date=START,end_date=END,
                                               frequency="d",adjustflag=flag)
                df=rows(rs)
                save_json(dest,{"source":"BaoStock","downloaded_at_utc":utcnow(),
                    "method":"query_history_k_data_plus",
                    "parameters":{"code":code,"fields":fields,"start_date":START,"end_date":END,
                                  "frequency":"d","adjustflag":flag},
                    "data":df.to_dict("records")})
                print("cn",code,"adjust",flag,len(df),flush=True)
    finally:bs.logout()

def fetch_us(root):
    def one(symbol):
        path=root/"raw"/f"{symbol}.json"
        body=get_json(f"https://api.nasdaq.com/api/quote/{symbol}/historical",
                      {"assetclass":"stocks","fromdate":START,"todate":END,"limit":5000},path)
        if not body.get("data") or body.get("status",{}).get("rCode")!=200:
            raise ValueError((symbol,body))
        table=body["data"]["tradesTable"]["rows"]
        if not table or len(table)!=body["data"]["totalRecords"]:
            raise ValueError((symbol,"incomplete or empty response"))
        print("us",symbol,len(table),table[-1]["date"],table[0]["date"],flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(one,US))

def fetch_crypto(root):
    lo=int(pd.Timestamp(START,tz="UTC").timestamp()*1000)
    hi=int(pd.Timestamp("2026-01-01",tz="UTC").timestamp()*1000)-1
    def one(base):
        symbol=base+"USDT"
        current=lo
        total=0
        while current<=hi:
            body=get_json("https://data-api.binance.vision/api/v3/klines",
                          {"symbol":symbol,"interval":"1d","startTime":current,"endTime":hi,
                           "limit":1000,"timeZone":"0"},root/"raw"/f"{symbol}_{current}.json")
            if not isinstance(body,list) or not body:raise ValueError((symbol,"empty klines",current,body))
            assert body[0][0]>=current and body[-1][0]<=hi
            total+=len(body)
            current=body[-1][0]+86400000
        print("crypto",symbol,total,flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(one,CRYPTO))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--market",required=True,choices=["cn","us","crypto"])
    p.add_argument("--work-dir",type=Path,default=Path("./download_work"))
    args=p.parse_args()
    root=args.work_dir/args.market
    (root/"raw").mkdir(parents=True,exist_ok=True)
    {"cn":fetch_cn,"us":fetch_us,"crypto":fetch_crypto}[args.market](root)
