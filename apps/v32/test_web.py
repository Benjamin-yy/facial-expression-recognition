"""3.2: single fast model only. Exercise shipped WASM inference, settings, responsive UI and interactive report in Chromium."""
import http.server,threading,json
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'ui-validation';OUT.mkdir(exist_ok=True)
class Quiet(http.server.SimpleHTTPRequestHandler):
    def __init__(self,*a,**kw):super().__init__(*a,directory=str(ROOT/'docs'),**kw)
    def log_message(self,*a):pass
server=http.server.ThreadingHTTPServer(('127.0.0.1',8765),Quiet)
threading.Thread(target=server.serve_forever,daemon=True).start()
with sync_playwright() as p:
    browser=p.chromium.launch(args=['--no-sandbox','--disable-dev-shm-usage'])
    page=browser.new_page(viewport={'width':1440,'height':960},device_scale_factor=1)
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    requested=[];page.on('request',lambda r:requested.append(r.url))
    page.goto('http://127.0.0.1:8765/?cpu',wait_until='networkidle')
    page.wait_for_function("document.getElementById('startBtn').disabled===false",timeout=90000)
    assert page.locator('#bars li').count()==7
    assert page.locator('#bars').inner_text().find('轻蔑')<0
    onnx=[u for u in requested if '.onnx' in u]
    assert len(onnx)==1 and '/model/v31/models/mbf/emotion.onnx' in onnx[0] and 'v=32' in onnx[0],onnx
    assert not any('mobilevit' in u or 'balanced' in u for u in requested),requested
    assert page.locator('#presetSeg button').all_inner_texts()==['极速','省电']
    page.locator('#presetSeg button[data-p=eco]').click()
    assert '省电' in page.locator('#status').inner_text()
    assert json.loads(page.evaluate("localStorage.getItem('emx-settings')"))['eco'] is True
    page.locator('#presetSeg button[data-p=fast]').click()
    assert [u for u in requested if '.onnx' in u]==onnx,'switching power mode must not load another model'
    assert page.locator('#csvBtn').count()==1
    assert 'v3.2/EmoNexus-Android.apk' in page.content() and 'EmoNexus 3.2' in page.content()
    page.locator('#settingsBtn').click();page.locator('#setFps').select_option('10')
    page.locator('#settings button.primary').click()
    for w,h in [(390,844),(820,1180),(1440,960)]:
        page.set_viewport_size({'width':w,'height':h});page.wait_for_timeout(150)
        assert page.locator('.toolbar').evaluate('(e)=>[...e.children].every(b=>b.scrollWidth<=b.clientWidth+1)')
        page.screenshot(path=str(OUT/f'web-{w}x{h}.png'),full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1'),page.evaluate('[...document.querySelectorAll(\"body *\")].filter(e=>e.getBoundingClientRect().right>innerWidth+1).map(e=>e.id||e.className).slice(0,20)')
    page.locator('#historyBtn').click();assert page.locator('#history').is_visible()
    page.locator('#history button.primary').click()
    classes=['anger','disgust','fear','happiness','sadness','surprise','neutral']
    data=dict(classes=classes,started='2026-11-29T00:00:00',model='UI test / synthetic data',mode='camera',
        markers=[dict(t=2,label='开场')],timeline=[dict(t=i*.5,k=3 if i<10 else 6,p=[.02,.02,.02,.88,.02,.02,.02] if i<10 else [.02,.02,.02,.02,.02,.02,.88]) for i in range(20)])
    template=(ROOT/'apps/shared/report.html').read_text(encoding='utf-8')
    assert not errors,errors
    page.close()
    page=browser.new_page(viewport={'width':1040,'height':1000})
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content(template.replace('__PAYLOAD__',json.dumps(data)))
    assert not errors,errors
    assert page.locator('#momentBars .row').count()==7
    assert page.locator('#momentLabel').inner_text()=='开心'
    page.locator('#seek').evaluate("(el)=>{el.value='19';el.dispatchEvent(new Event('input'))}")
    assert page.locator('#momentLabel').inner_text()=='平静'
    assert page.locator('#matrix div').count()==64
    assert '开场' in page.locator('#marks').inner_text()
    page.screenshot(path=str(OUT/'report-studio.png'),full_page=True)
    assert not errors,errors
    browser.close()
server.shutdown()
print('WEB 3.2 SINGLE FAST MODEL, POWER MODE, CSV, SEVEN LABELS, WASM MODEL, REPORT SCRUBBER AND RESPONSIVE LAYOUT: PASS')
