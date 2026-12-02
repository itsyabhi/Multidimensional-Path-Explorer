"""Takes app screenshots for the slide deck (headless Chrome via DevTools). Run: .venv-dr/bin/python src/ppt_screens.py"""
import json, subprocess, time, base64, urllib.request, websocket, sys
OUT = "report/ppt_assets/"
chrome = subprocess.Popen(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--remote-debugging-port=9333", "--remote-allow-origins=*", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--window-size=1500,2900", "--user-data-dir=/tmp/chrome_ppt_prof", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(4)
tabs = json.load(urllib.request.urlopen("http://localhost:9333/json"))
ws = websocket.create_connection([t for t in tabs if t["type"] == "page"][0]["webSocketDebuggerUrl"], timeout=120, suppress_origin=True)
mid = [0]
def call(method, **p):
    mid[0] += 1; ws.send(json.dumps({"id": mid[0], "method": method, "params": p}))
    while True:
        r = json.loads(ws.recv())
        if r.get("id") == mid[0]: return r
def js(code):
    r = call("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True)
    if "exceptionDetails" in r.get("result", {}): print("JS ERR", r["result"]["exceptionDetails"].get("exception", {}).get("description", "")[:300])
    return r.get("result", {}).get("result", {}).get("value")
def shot(name, h=2900):
    time.sleep(2.5)
    r = call("Page.captureScreenshot", format="png", clip={"x": 0, "y": 0, "width": 1500, "height": h, "scale": 1}, captureBeyondViewport=True)
    open(OUT + name, "wb").write(base64.b64decode(r["result"]["data"])); print("saved", name)
call("Emulation.setDeviceMetricsOverride", width=1500, height=2900, deviceScaleFactor=1, mobile=False)
call("Page.navigate", url="http://localhost:8765/index.html")
for _ in range(60):
    time.sleep(2)
    if js("typeof S!=='undefined' && S.N>0 && !!S.pos && !!S.pos.tsne && document.getElementById('loading').style.display!=='block'"): break
time.sleep(3)
print("modes", js("JSON.stringify([...document.getElementById('mode').options].map(o=>o.value))"))
print("N", js("S.N"), "off43", js("S.off[43]"))
shot("s1_default.png")
# colour by token kind
js("document.getElementById('mode').value='kind'; document.getElementById('mode').dispatchEvent(new Event('change'))"); shot("s2_kind.png")
# kept-close (rank) with brush in UMAP
js("document.getElementById('mode').value='trust'; document.getElementById('mode').dispatchEvent(new Event('change'))")
js("(()=>{const v=S.views.umap; const W=v.oc.width/ (window.devicePixelRatio||1), H=v.oc.height/(window.devicePixelRatio||1); setBrushFromRect(v,{x0:W*0.30,y0:H*0.28,x1:W*0.68,y1:H*0.66}); v.dirty=true;})()")
shot("s3_trust_brush.png")
# clear brush, select path 43 + two others, path-type colour
js("clearBrush(); document.getElementById('mode').value='type'; document.getElementById('mode').dispatchEvent(new Event('change'))")
js("pinToken(S.off[21]+800,true); pinToken(S.off[44]+5014,true); pinToken(S.off[43]+5922,true)")
shot("s4_selected.png")
print(js("document.getElementById('mode').value"))
ws.close(); chrome.terminate()
