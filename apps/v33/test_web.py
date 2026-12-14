"""3.3: UI release on the single 3.1 fast model. Exercise shipped WASM inference, landing/hero + v3.3 downloads,
settings, history, fake-camera start/stop, responsive layout (phone/tablet/desktop, light and dark) and the interactive report."""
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
REL='https://github.com/Benjamin-yy/facial-expression-recognition/releases/download/v3.3/'
def no_overflow(page):
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1'),page.evaluate('[...document.querySelectorAll("body *")].filter(e=>e.getBoundingClientRect().right>innerWidth+1).map(e=>e.id||e.className).slice(0,20)')
    assert page.locator('.toolbar').evaluate('(e)=>[...e.children].every(b=>b.scrollWidth<=b.clientWidth+1)')
with sync_playwright() as p:
    browser=p.chromium.launch(args=['--no-sandbox','--disable-dev-shm-usage','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'])
    ctx=browser.new_context(viewport={'width':1440,'height':960},device_scale_factor=1,permissions=['camera'])
    page=ctx.new_page()
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    requested=[];page.on('request',lambda r:requested.append(r.url))
    page.goto('http://127.0.0.1:8765/?cpu',wait_until='networkidle')
    page.wait_for_function("document.getElementById('startBtn').disabled===false",timeout=90000)
    # single model only, cache-busted for 3.3
    onnx=[u for u in requested if '.onnx' in u]
    assert len(onnx)==1 and '/model/v31/models/mbf/emotion.onnx' in onnx[0] and 'v=33' in onnx[0],onnx
    assert not any('mobilevit' in u or 'balanced' in u for u in requested),requested
    assert any('style.css?v=33' in u for u in requested) and any('app.js?v=33' in u for u in requested)
    # landing hero with clear v3.3 download buttons
    assert page.locator('.hero h1').is_visible()
    hrefs=page.locator('.hero .cta a').evaluate_all('(a)=>a.map(x=>x.getAttribute("href"))')
    assert any(h.startswith(REL+'EmoNexus-Android.apk') for h in hrefs) and any(h.startswith(REL+'EmoNexus-Windows-x64.zip') for h in hrefs),hrefs
    cards=page.locator('.downloads .dl-card').evaluate_all('(a)=>a.map(x=>x.getAttribute("href"))')
    assert len(cards)==2 and all(h.startswith(REL) for h in cards),cards
    assert '先卸载 3.2' in page.locator('#androidNotice').inner_text()
    content=page.content()
    assert 'EmoNexus 3.3' in content and 'v3.2/' not in content
    # live panel
    assert page.locator('#bars li').count()==7
    assert page.locator('#bars').inner_text().find('轻蔑')<0
    assert page.locator('#presetSeg button').all_inner_texts()==['极速','省电']
    page.locator('#presetSeg button[data-p=eco]').click()
    assert '省电' in page.locator('#status').inner_text()
    assert json.loads(page.evaluate("localStorage.getItem('emx-settings')"))['eco'] is True
    page.locator('#presetSeg button[data-p=fast]').click()
    assert [u for u in requested if '.onnx' in u]==onnx,'switching power mode must not load another model'
    assert page.locator('#csvBtn').count()==1
    assert page.locator('#startBtn svg').count()==1
    # fake camera: start/stop keeps the icon + label structure and the result card outside the stage
    page.locator('#startBtn').click()
    page.wait_for_function("document.getElementById('startBtn').className==='stop'",timeout=20000)
    page.wait_for_timeout(1500)
    assert page.locator('#startBtn span').inner_text()=='停止' and page.locator('#startBtn svg').count()==1
    st=page.locator('#stage').bounding_box();rs=page.locator('#result').bounding_box()
    assert rs['y']>=st['y']+st['height']-1,'result card must not cover the camera'
    assert page.locator('#timer').is_visible()
    page.screenshot(path=str(OUT/'web-camera-1440x960.png'))
    page.locator('#startBtn').click()
    assert page.locator('#startBtn span').inner_text()=='开启摄像头' and 'primary' in page.locator('#startBtn').get_attribute('class')
    # settings sheet
    page.locator('#settingsBtn').click();page.wait_for_timeout(350)
    page.screenshot(path=str(OUT/'web-settings.png'))
    page.locator('#setFps').select_option('10')
    page.locator('#settings button.primary').click()
    page.wait_for_function("JSON.parse(localStorage.getItem('emx-settings')||'{}').fps===10",timeout=5000)
    # history sheet (empty state)
    page.locator('#historyBtn').click();assert page.locator('#history').is_visible()
    page.wait_for_timeout(350);page.screenshot(path=str(OUT/'web-history.png'))
    page.locator('#history button.primary').click()
    for tab in ['timeline','portrait','live']:
        page.locator(f'#tabs button[data-t={tab}]').click();assert page.locator(f'#tab-{tab}').is_visible()
    for w,h in [(390,844),(820,1180),(1440,960)]:
        page.set_viewport_size({'width':w,'height':h});page.wait_for_timeout(200)
        no_overflow(page)
        page.screenshot(path=str(OUT/f'web-{w}x{h}.png'),full_page=True)
    page.evaluate("document.documentElement.dataset.theme='dark'")
    for w,h in [(390,844),(1440,960)]:
        page.set_viewport_size({'width':w,'height':h});page.wait_for_timeout(200)
        no_overflow(page)
        page.screenshot(path=str(OUT/f'web-dark-{w}x{h}.png'),full_page=True)
    assert not errors,errors
    page.close()
    classes=['anger','disgust','fear','happiness','sadness','surprise','neutral']
    data=dict(classes=classes,started='2026-11-29T00:00:00',model='UI test / synthetic data',mode='camera',
        markers=[dict(t=2,label='开场')],timeline=[dict(t=i*.5,k=3 if i<10 else 6,p=[.02,.02,.02,.88,.02,.02,.02] if i<10 else [.02,.02,.02,.02,.02,.02,.88]) for i in range(20)])
    template=(ROOT/'apps/shared/report.html').read_text(encoding='utf-8')
    for name,w in [('report-studio.png',1040),('report-studio-390.png',390)]:
        page=browser.new_page(viewport={'width':w,'height':1000})
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_content(template.replace('__PAYLOAD__',json.dumps(data)))
        assert not errors,errors
        assert page.locator('#momentBars .row').count()==7
        assert page.locator('#momentLabel').inner_text()=='开心'
        page.locator('#seek').evaluate("(el)=>{el.value='19';el.dispatchEvent(new Event('input'))}")
        assert page.locator('#momentLabel').inner_text()=='平静'
        assert page.locator('#matrix div').count()==64
        assert '开场' in page.locator('#marks').inner_text()
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        page.screenshot(path=str(OUT/name),full_page=True)
        page.close()
    assert not errors,errors
    browser.close()
server.shutdown()
print('WEB 3.3 HERO + V3.3 DOWNLOADS, SINGLE FAST MODEL, POWER MODE, FAKE CAMERA START/STOP, SETTINGS, HISTORY, CSV, SEVEN LABELS, WASM MODEL, REPORT SCRUBBER AND RESPONSIVE LIGHT/DARK LAYOUT: PASS')
