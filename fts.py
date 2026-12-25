# V.I.V FTS Scanner | python fts.py setup | live | eod
import io, os, sys, time, datetime as dt
from zoneinfo import ZoneInfo
import pandas as pd, requests

IST = ZoneInfo("Asia/Kolkata")
SERIES = ["EQ", "BE", "BZ"]          # SME (SM/ST) excluded
BASE = "https://nsearchives.nseindia.com"
HDR = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.nseindia.com/"}

def fetch(url):
    r = requests.get(url, headers=HDR, timeout=30)
    if r.status_code == 404: return None
    r.raise_for_status()             # any other failure stops the scan
    return r.text

def csv(text):
    d = pd.read_csv(io.StringIO(text), skipinitialspace=True)
    d.columns = d.columns.str.strip()
    for c in d.select_dtypes(exclude="number"): d[c] = d[c].str.strip()
    return d

def universe():
    eq = csv(fetch(BASE + "/content/equities/EQUITY_L.csv"))   # no ETFs
    fo = csv(fetch(BASE + "/content/fo/fo_mktlots.csv"))
    return set(eq["SYMBOL"]) - set(fo["SYMBOL"])

def history(days=500):
    os.makedirs("bhav", exist_ok=True)
    out, today = [], dt.datetime.now(IST).date()
    for k in range(days, -1, -1):    # weekends too: Muhurat/special sessions
        d = today - dt.timedelta(k)
        f = f"bhav/{d:%Y%m%d}.csv"
        if os.path.exists(f): text = open(f).read()
        else:
            text = fetch(f"{BASE}/products/content/sec_bhavdata_full_{d:%d%m%Y}.csv")
            if text is None: continue
            open(f, "w").write(text); time.sleep(0.3)
        x = csv(text); x = x[x["SERIES"].isin(SERIES)]
        x = x[["SYMBOL","PREV_CLOSE","OPEN_PRICE","HIGH_PRICE","LOW_PRICE","CLOSE_PRICE","TTL_TRD_QNTY"]]
        x.columns = ["sym","pc","o","h","l","c","v"]
        out.append(x.assign(date=pd.Timestamp(d)))
    return pd.concat(out, ignore_index=True)

def adjust(sym, d):
    """adjustments.csv: symbol,ex_date,factor  (1:1 bonus = 0.5)"""
    done = set()
    if os.path.exists("adjustments.csv"):
        a = pd.read_csv("adjustments.csv", parse_dates=["ex_date"])
        for r in a[a.symbol == sym].itertuples():
            m = d.date < r.ex_date
            d.loc[m, ["pc","o","h","l","c"]] *= r.factor
            d.loc[m, "v"] /= r.factor
            done.add(r.ex_date)
    prior = d.c.shift()
    odd = (((d.pc / d.c.shift() - 1).abs() > 0.01) | ((d.o / prior - 1).abs() > 0.15))
    bad = [x for x in d.date[odd].iloc[-260:] if x not in done]
    return d, bad

def setup_conditions(d, i):
    """Conditions 2-17. Row i = '1 day ago', i-1 = '2 days ago'."""
    H, L, C, V = d.h, d.l, d.c, d.v
    e10 = C.ewm(span=10, adjust=False).mean()
    e20 = C.ewm(span=20, adjust=False).mean()
    s50 = C.rolling(50).mean()
    mh30 = H.rolling(30).max()
    j, k = i - 1, i - 2              # 2 and 3 days ago
    return {
      2:  H.iat[i] <= mh30.iat[j],
      3:  e10.iat[i] > e20.iat[i],
      4:  e20.iat[i] > s50.iat[i],
      5:  e10.iat[i] > e10.iat[j],
      6:  e20.iat[i] > e20.iat[j],
      7:  mh30.iat[i] >= L.rolling(60).min().iat[i] * 1.20,
      8:  C.iat[i] >= H.rolling(252).max().iat[i] * 0.85,
      9:  C.iat[i] > e10.iat[i],
      10: C.iat[j] > e10.iat[j],
      11: C.iat[k] > e10.iat[k],
      12: L.iat[i] > e20.iat[i],
      13: L.iat[j] > e20.iat[j],
      14: L.iat[k] > e20.iat[k],
      15: L.rolling(3).min().iat[i] >= mh30.iat[j] * 0.87,
      16: V.rolling(3).mean().iat[i] < V.rolling(20).mean().iat[i],
      17: (C * V).rolling(20).mean().iat[i] >= 50_000_000,
    }, mh30.iat[i]

def scan(mode):
    uni, data = universe(), history()
    last = data.date.max()
    print("Data as of:", last.date())
    rows, short, review = [], [], []
    for sym, d in data[data.sym.isin(uni)].groupby("sym"):
        d = d.sort_values("date").reset_index(drop=True)
        if d.date.iat[-1] != last: continue
        d, bad = adjust(sym, d)
        if bad: review.append((sym, ";".join(str(x.date()) for x in bad)))
        i = len(d) - (1 if mode == "setup" else 2)   # the '1 day ago' row
        if i + 1 < 252: short.append(sym); continue
        cond, pivot = setup_conditions(d, i)
        if not all(cond.values()): continue
        row = {"symbol": sym, "pivot": round(pivot, 2), "close": d.c.iat[-1],
               "CA_CHECK": bool(bad), "asof": str(last.date())}
        if mode == "eod":
            if not d.h.iat[-1] > pivot: continue      # condition 1
            row["high"] = d.h.iat[-1]
            row["CONFIRMED_CLOSE"] = d.c.iat[-1] > pivot
            row["price_100_2000"] = 100 <= d.c.iat[-1] <= 2000
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv("watchlist.csv" if mode == "setup" else "eod.csv", index=False)
    pd.DataFrame(short, columns=["symbol"]).to_csv("insufficient_history.csv", index=False)
    pd.DataFrame(review, columns=["symbol","dates"]).to_csv("ca_review.csv", index=False)
    print(res.to_string(index=False) if rows else "No matches")
    print(f"Not evaluated (<252 bars): {len(short)} | Corporate-action review: {len(review)}")

CHECK = ["AETHER", "DATAPATTNS", "GMMPFAUDLR"]   # compare with Chartink

def why():
    eq = set(csv(fetch(BASE + "/content/equities/EQUITY_L.csv"))["SYMBOL"])
    fo = set(csv(fetch(BASE + "/content/fo/fo_mktlots.csv"))["SYMBOL"])
    data = history()
    for sym in CHECK:
        print("\n=== WHY:", sym, "===")
        if sym not in eq: print("Not in EQUITY_L")
        if sym in fo: print("EXCLUDED: F&O stock")
        d = data[data.sym == sym].sort_values("date").reset_index(drop=True)
        if len(d) < 2: print("No EQ/BE/BZ rows"); continue
        d, bad = adjust(sym, d)
        print("bars:", len(d), "| last:", d.date.iat[-1].date(),
              "| CA review:", [str(x.date()) for x in bad])
        i = len(d) - 2
        cond, pivot = setup_conditions(d, i)
        cond = {1: d.h.iat[-1] > pivot, **cond}
        if i + 1 < 252: print("Under 252 bars: not evaluated by scan")
        print("high", d.h.iat[-1], "| pivot", pivot)
        print("FAILED:", [n for n, ok in cond.items() if not ok] or "none")

def live(poll=60):
    import yfinance as yf            # unofficial, may be delayed
    w = pd.read_csv("watchlist.csv")
    if w.empty: return print("Watchlist empty")
    asof = dt.date.fromisoformat(w["asof"].iat[0])
    if asof >= dt.datetime.now(IST).date(): return print("Run live on the next session")
    print("Pivots from", asof, "- must be the previous trading day")
    seen, magic = set(), set()
    while True:
        now = dt.datetime.now(IST)
        for r in w.itertuples():
            q = yf.Ticker(r.symbol + ".NS").history(period="1d", interval="15m")
            if q.empty or q.index[-1].date() != now.date():
                print("NO LIVE DATA:", r.symbol); continue
            high, ltp = q.High.max(), q.Close.iat[-1]
            if high <= r.pivot: continue
            if r.symbol not in seen:
                seen.add(r.symbol)
                print(f"{now:%H:%M} INTRADAY BREAKOUT (unconfirmed) {r.symbol} "
                      f"high {high:.2f} > pivot {r.pivot}"
                      + ("  [CA CHECK]" if r.CA_CHECK else ""))
            done = q[q.index + pd.Timedelta(minutes=15) <= now]   # closed candles
            if (r.symbol not in magic and len(done) and 100 <= ltp <= 2000
                    and done.Close.iat[-1] > done.Open.iat[-1]):
                magic.add(r.symbol)
                print(f"{now:%H:%M} MAGIC OK {r.symbol} price {ltp:.2f}, 15m green")
        if now.time() >= dt.time(15, 30): break
        time.sleep(poll)

if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "setup"
    if m == "live": live()
    else:
        scan(m)
        if m == "eod": why()
