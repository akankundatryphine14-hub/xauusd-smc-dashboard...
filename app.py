import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="XAUUSD SMC Desk", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
.block-container{padding-top:1rem;padding-bottom:2rem;max-width:1100px}
[data-testid="stMetric"]{background:rgba(120,120,120,.08);padding:.65rem;border-radius:12px}
@media(max-width:640px){.block-container{padding-left:.7rem;padding-right:.7rem}h1{font-size:1.6rem!important}}
</style>
""", unsafe_allow_html=True)

st.title("📈 XAUUSD SMC Desk")
st.caption("Mobile web dashboard · Paper trading only")

with st.sidebar:
    st.subheader("Strategy & risk settings")
    balance = st.number_input("Virtual balance (USD)", 1.0, value=30.0, step=5.0)
    risk_pct = st.slider("Risk per simulated position (%)", 0.1, 1.0, 0.5, 0.1)
    rr = st.slider("Take-profit R multiple", 1.0, 5.0, 2.0, 0.5)
    max_positions = st.selectbox("Maximum simultaneous positions", [1, 2, 3], index=2)
    contract_oz = st.number_input("Contract size (oz per lot)", 1.0, value=100.0)
    daily_loss = st.slider("Daily loss limit (%)", 0.5, 5.0, 2.0, 0.5)
    combined_risk = st.slider("Combined open-risk cap (%)", 0.2, 2.0, 1.0, 0.1)
    blackout = st.selectbox("CPI/NFP blackout ± minutes", [15, 30, 60, 90, 120], index=1)
    min_score = st.slider("Minimum setup score / 7", 3, 7, 5)

st.info("Trading-day filter: Wednesday and Thursday (UTC). Upload historical XAUUSD candles and, optionally, a CPI/NFP calendar.")

def read_prices(f):
    d = pd.read_csv(f)
    d.columns = [str(c).strip().lower() for c in d.columns]
    need = ["timestamp", "open", "high", "low", "close"]
    if any(c not in d.columns for c in need):
        raise ValueError("Price CSV needs: timestamp, open, high, low, close.")
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True, errors="coerce")
    for c in need[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=need).sort_values("timestamp").drop_duplicates("timestamp")
    if len(d) < 100:
        raise ValueError("Upload at least 100 valid candles, preferably 5-minute data.")
    if (d[["open","high","low","close"]] <= 0).any().any():
        raise ValueError("Prices must be positive.")
    if (d.high < d[["open","close","low"]].max(axis=1)).any() or (d.low > d[["open","close","high"]].min(axis=1)).any():
        raise ValueError("Some candles have inconsistent high/low values.")
    return d.reset_index(drop=True)

def resample(d, rule):
    # Right-labelled bars are only available after the candle has closed.
    return d.set_index("timestamp").resample(rule, label="right", closed="right").agg(
        open=("open","first"), high=("high","max"), low=("low","min"), close=("close","last")
    ).dropna()

def pivots(s, high=True, left=3, right=3):
    a=s.to_numpy(); out=np.full(len(a),np.nan)
    for i in range(left,len(a)-right):
        w=a[i-left:i+right+1]
        if (high and a[i]==np.max(w)) or ((not high) and a[i]==np.min(w)):
            out[i]=a[i]
    return pd.Series(out,index=s.index).ffill()

def merge_tf(base, tf, cols, suffix):
    t=tf[cols].reset_index()
    z=pd.merge_asof(base.sort_values("timestamp"),t.sort_values("timestamp"),
                    on="timestamp",direction="backward")
    return z.rename(columns={c:f"{c}_{suffix}" for c in cols})

def analyse(d):
    x=d.copy().sort_values("timestamp")
    d1=resample(d,"1D")
    d1["bias"]=np.where(d1.close>=d1.close.ewm(span=20,adjust=False).mean(),1,-1)
    h4=resample(d,"4h")
    h4["support"]=pivots(h4.low,high=False)
    h4["resistance"]=pivots(h4.high,high=True)
    m30=resample(d,"30min")
    m30["prior_hi"]=m30.high.rolling(10).max().shift(1)
    m30["prior_lo"]=m30.low.rolling(10).min().shift(1)
    m30["bos_up"]=m30.close>m30.prior_hi
    m30["bos_down"]=m30.close<m30.prior_lo
    m30["structure"]=np.select([m30.bos_up,m30.bos_down],[1,-1],default=np.nan)
    m30["structure"]=pd.Series(m30.structure,index=m30.index).ffill().fillna(0)
    m15=resample(d,"15min")
    prev_hi=m15.high.rolling(12).max().shift(1)
    prev_lo=m15.low.rolling(12).min().shift(1)
    m15["sweep_high"]=(m15.high>prev_hi)&(m15.close<prev_hi)
    m15["sweep_low"]=(m15.low<prev_lo)&(m15.close>prev_lo)
    candle_range=(m15.high-m15.low).replace(0,np.nan)
    body=(m15.close-m15.open).abs()
    m15["bull_candle"]=(m15.close>m15.open)&(body/candle_range>.45)
    m15["bear_candle"]=(m15.close<m15.open)&(body/candle_range>.45)
    m15["fvg_bull"]=m15.low>m15.high.shift(2)
    m15["fvg_bear"]=m15.high<m15.low.shift(2)
    m5=resample(d,"5min")
    m5["bull_engulf"]=(m5.close>m5.open)&(m5.close.shift(1)<m5.open.shift(1))&(m5.close>m5.open.shift(1))&(m5.open<m5.close.shift(1))
    m5["bear_engulf"]=(m5.close<m5.open)&(m5.close.shift(1)>m5.open.shift(1))&(m5.close<m5.open.shift(1))&(m5.open>m5.close.shift(1))
    x=merge_tf(x,d1,["bias"],"1D")
    x=merge_tf(x,h4,["support","resistance"],"4H")
    x=merge_tf(x,m30,["structure","bos_up","bos_down"],"30M")
    x=merge_tf(x,m15,["sweep_high","sweep_low","bull_candle","bear_candle","fvg_bull","fvg_bear"],"15M")
    x=merge_tf(x,m5,["bull_engulf","bear_engulf"],"5M")
    for c in x.columns:
        if c.startswith(("bos_","sweep_","bull_","bear_","fvg_")):
            x[c]=x[c].fillna(False).astype(bool)
    return x

def read_news(f):
    if f is None:
        return pd.DataFrame(columns=["timestamp","event"])
    n=pd.read_csv(f); n.columns=[str(c).strip().lower() for c in n.columns]
    if not {"timestamp","event"}.issubset(n.columns):
        raise ValueError("News CSV needs timestamp,event.")
    n["timestamp"]=pd.to_datetime(n.timestamp,utc=True,errors="coerce")
    n=n.dropna(subset=["timestamp"])
    return n[n.event.astype(str).str.contains(r"CPI|NFP|NON.?FARM",case=False,regex=True)]

def signals(x,news,minutes,threshold):
    out=x.copy(); ss=[]; scores=[]; blocks=[]
    for _,r in x.iterrows():
        bias=int(r.bias_1D) if pd.notna(r.bias_1D) else 0
        structure=int(r.structure_30M) if pd.notna(r.structure_30M) else 0
        buy=[bias==1,structure==1,r.sweep_low_15M,r.bull_candle_15M,r.fvg_bull_15M,r.bull_engulf_5M,
             pd.notna(r.support_4H) and r.close>=r.support_4H]
        sell=[bias==-1,structure==-1,r.sweep_high_15M,r.bear_candle_15M,r.fvg_bear_15M,r.bear_engulf_5M,
              pd.notna(r.resistance_4H) and r.close<=r.resistance_4H]
        bscore,sscore=sum(buy),sum(sell)
        blocked=not news.empty and bool(((news.timestamp-r.timestamp).abs()<=pd.Timedelta(minutes=minutes)).any())
        allowed=r.timestamp.weekday() in (2,3)
        sig="WAIT"
        if allowed and not blocked:
            if bscore>=threshold and bscore>sscore: sig="BUY"
            elif sscore>=threshold and sscore>bscore: sig="SELL"
        ss.append(sig); scores.append(max(bscore,sscore)); blocks.append(blocked)
    out["signal"]=ss; out["score"]=scores; out["news_blocked"]=blocks
    return out

def lots_for(balance,risk,entry,stop,contract):
    dist=abs(entry-stop)
    return 0 if dist==0 else (balance*risk/100)/(dist*contract)

def backtest(x,starting,risk,rr,contract,maxpos,daily_limit,open_limit):
    cash=float(starting); opened=[]; history=[]; day_open={}
    for i,r in x.iterrows():
        remain=[]
        for p in opened:
            hit_sl=(r.low<=p["sl"]) if p["side"]=="BUY" else (r.high>=p["sl"])
            hit_tp=(r.high>=p["tp"]) if p["side"]=="BUY" else (r.low<=p["tp"])
            if hit_sl or hit_tp:
                px=p["sl"] if hit_sl else p["tp"]
                pnl=(px-p["entry"])*p["lots"]*contract*(1 if p["side"]=="BUY" else -1)
                cash+=pnl; history.append({**p,"exit_time":r.timestamp,"exit":px,"pnl":pnl,"outcome":"SL" if hit_sl else "TP"})
            else: remain.append(p)
        opened=remain; day=r.timestamp.date(); day_open.setdefault(day,cash)
        if day_open[day]-cash>=day_open[day]*daily_limit/100: continue
        if r.signal not in ("BUY","SELL") or len(opened)>=maxpos: continue
        vol=float((x.iloc[max(0,i-12):i+1].high-x.iloc[max(0,i-12):i+1].low).median())
        if not np.isfinite(vol) or vol<=0: continue
        entry=float(r.close); side=r.signal; dist=max(vol*1.5,entry*.0008)
        sl=entry-dist if side=="BUY" else entry+dist
        tp=entry+dist*rr if side=="BUY" else entry-dist*rr
        size=lots_for(cash,risk,entry,sl,contract); risk_cash=size*dist*contract
        if sum(p["risk"] for p in opened)+risk_cash>cash*open_limit/100: continue
        opened.append({"entry_time":r.timestamp,"side":side,"entry":entry,"sl":sl,"tp":tp,"lots":size,"risk":risk_cash,"score":int(r.score)})
    for p in opened:
        px=float(x.iloc[-1].close); pnl=(px-p["entry"])*p["lots"]*contract*(1 if p["side"]=="BUY" else -1)
        cash+=pnl; history.append({**p,"exit_time":x.iloc[-1].timestamp,"exit":px,"pnl":pnl,"outcome":"MARKED_OPEN"})
    return pd.DataFrame(history),cash

price_file=st.file_uploader("① Upload XAUUSD price candles (CSV)",type="csv")
news_file=st.file_uploader("② Upload CPI/NFP calendar (optional CSV)",type="csv")

if price_file:
    try:
        raw=read_prices(price_file); news=read_news(news_file)
        data=signals(analyse(raw),news,blackout,min_score)
        trades,ending=backtest(data,balance,risk_pct,rr,contract_oz,max_positions,daily_loss,combined_risk)
        last=data.iloc[-1]
        bias="Bullish" if last.bias_1D==1 else "Bearish"
        a,b,c=st.columns(3)
        a.metric("Latest XAUUSD",f"${last.close:,.2f}")
        b.metric("1D trend",bias)
        c.metric("Latest signal",last.signal)
        st.caption(f"Last data timestamp: {last.timestamp} UTC · Confluence: {int(last.score)}/7")
        tabs=st.tabs(["📊 Chart","🧭 Timeframes","🧮 Lot calculator","🧪 Backtest","📰 News"])
        with tabs[0]:
            fig=go.Figure(go.Candlestick(x=data.timestamp,open=data.open,high=data.high,low=data.low,close=data.close,name="XAUUSD"))
            for label,symbol in [("BUY","triangle-up"),("SELL","triangle-down")]:
                q=data[data.signal==label]
                fig.add_trace(go.Scatter(x=q.timestamp,y=q.close,mode="markers",name=label,marker_symbol=symbol,marker_size=10))
            fig.update_layout(height=460,xaxis_rangeslider_visible=False,margin=dict(l=5,r=5,t=20,b=5))
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
            st.subheader("Latest qualified signals")
            q=data[data.signal!="WAIT"][["timestamp","close","signal","score"]].tail(20)
            st.dataframe(q,use_container_width=True,hide_index=True)
        with tabs[1]:
            snapshot=[
                ["1D","Trend",bias],
                ["4H","Support",f"{last.support_4H:.2f}" if pd.notna(last.support_4H) else "Not established"],
                ["4H","Resistance",f"{last.resistance_4H:.2f}" if pd.notna(last.resistance_4H) else "Not established"],
                ["30M","Structure","Bullish" if last.structure_30M==1 else ("Bearish" if last.structure_30M==-1 else "Unclear")],
                ["15M","Liquidity sweep","Low-side" if last.sweep_low_15M else ("High-side" if last.sweep_high_15M else "None")],
                ["15M","FVG","Bullish" if last.fvg_bull_15M else ("Bearish" if last.fvg_bear_15M else "None")],
                ["5M","Engulfing","Bullish" if last.bull_engulf_5M else ("Bearish" if last.bear_engulf_5M else "None")]]
            st.dataframe(pd.DataFrame(snapshot,columns=["Timeframe","Tool","Latest reading"]),use_container_width=True,hide_index=True)
            st.caption("BOS, CHoCH, FVG and liquidity are simplified OHLC proxies, not definitive institutional order-flow detection.")
        with tabs[2]:
            x1,x2=st.columns(2)
            with x1: cb=st.number_input("Virtual balance ($)",1.0,value=float(balance),key="cb")
            with x2: ce=st.number_input("Entry price",.01,value=float(last.close),key="ce")
            x3,x4=st.columns(2)
            with x3: cs=st.number_input("Stop-loss price",.01,value=float(last.close*.995),key="cs")
            with x4: co=st.number_input("Contract size (oz/lot)",1.0,value=float(contract_oz),key="co")
            st.metric("Illustrative lot size",f"{lots_for(cb,risk_pct,ce,cs,co):.4f} lots")
            st.write(f"Estimated cash risk: **${cb*risk_pct/100:.2f}**")
            st.warning("Excludes spread, commission, slippage, swaps, margin and broker-specific lot rules.")
        with tabs[3]:
            pnl=ending-balance
            wins=(trades.pnl>0).mean()*100 if len(trades) else 0
            x1,x2,x3=st.columns(3)
            x1.metric("Virtual ending balance",f"${ending:,.2f}",f"{pnl:+.2f}")
            x2.metric("Trades",len(trades))
            x3.metric("Positive trade share",f"{wins:.1f}%" if len(trades) else "—")
            st.dataframe(trades,use_container_width=True,hide_index=True) if len(trades) else st.info("No trades passed the filters.")
            if len(trades): st.download_button("Download trade log",trades.to_csv(index=False),"paper_trades.csv","text/csv")
        with tabs[4]:
            if news.empty: st.warning("No CPI/NFP calendar uploaded. News filtering is inactive.")
            else:
                st.success(f"{len(news)} CPI/NFP events loaded.")
                st.dataframe(news,use_container_width=True,hide_index=True)
                st.caption(f"Signals blocked within ±{blackout} minutes of listed event times.")
        st.download_button("Download signal data CSV",data.to_csv(index=False),"xauusd_signals.csv","text/csv")
    except Exception as e:
        st.error(str(e))
else:
    st.info("Upload your price CSV to activate the dashboard.")
    st.markdown("**Price CSV headings:** `timestamp,open,high,low,close`  \n**News CSV headings:** `timestamp,event`")
    st.code("timestamp,open,high,low,close\n2026-01-05T00:00:00Z,4300,4305,4298,4302\n",language="csv")

with st.expander("Important limitations"):
    st.write("""
    Paper trading only: no broker connection, live orders or leverage execution.
    No strategy produces guaranteed 100% setups or guaranteed returns.
    This version uses simplified OHLC proxies for SMC concepts; full validated OB and CHoCH rules are not yet implemented.
    The backtest omits spread, fees, slippage, swaps, gaps and realistic fills; when SL and TP are both touched in one candle, SL is assumed first.
    News filtering depends on the uploaded calendar and correct UTC timestamps. Trading days are Wednesday and Thursday UTC.
    Contract size defaults to an illustrative 100 troy ounces per lot; broker specifications vary.
    """)
