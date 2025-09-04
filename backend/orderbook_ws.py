import asyncio, websockets, json, sqlite3, sys, time
pair, interval = sys.argv[1], sys.argv[2]
DB = "orderbook.db"
conn = sqlite3.connect(DB)
c = conn.cursor()
c.execute("CREATE TABLE IF NOT EXISTS orderbook (ts REAL, bid REAL, ask REAL, spread REAL, bid_vol REAL, ask_vol REAL, imbalance REAL)")
conn.commit()
async def main():
    url = f"wss://stream.binance.com:9443/ws/{pair.lower()}@depth5@100ms"
    async with websockets.connect(url) as ws:
        async for msg in ws:
            data = json.loads(msg)
            ts = time.time()
            bids = sum(float(b[1]) for b in data['bids'])
            asks = sum(float(a[1]) for a in data['asks'])
            bb = float(data['bids'][0][0])
            aa = float(data['asks'][0][0])
            spread = aa - bb
            imb = (bids - asks)/(bids + asks + 1e-9)
            conn.execute("INSERT INTO orderbook VALUES (?,?,?,?,?,?,?)",(ts,bb,aa,spread,bids,asks,imb))
            conn.commit()
asyncio.run(main())