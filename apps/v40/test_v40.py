"""4.0 contract tests: same single model, motion layer identical across platforms, versions bumped, report shared."""
import hashlib, json, math, subprocess, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'apps/windows'))
from emotion_session import CLASSES, ZH, N, Stabilizer, EmotionSession, headline
import motion_layer as ML
SHA = '32bb1c7293e407c8814adbdf3557eb88587afefd2f5128f0c433405fa8a3f07c'

class Contract(unittest.TestCase):
    def test_top_shares(self):
        s = EmotionSession()
        for i in range(4): s.add([0, 0, 0, 1, 0, 0, 0], i * .5, True, label=3)
        s.add([0, 0, 0, 0, 1, 0, 0], 2.5, True, label=4)
        self.assertEqual([z for z, _ in s.top_shares()], ["开心", "悲伤"])
        self.assertEqual(s.payload()["version"], "4.0")
    def test_seven_exact_labels(self):
        self.assertEqual(CLASSES, ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral'])
        for k in range(7):
            p = [.02] * 7; p[k] = .88
            i, state, q = Stabilizer().single(p)
            self.assertEqual(headline(i, state, q), ZH[k])
    def test_mark_and_exports(self):
        s = EmotionSession(); s.add([0, 0, 0, 1, 0, 0, 0], 1.5, True); self.assertTrue(s.mark('开场'))
        self.assertIn('happiness', s.csv()); self.assertNotIn('motion_', s.csv())
        self.assertIn('变化路径', s.html_report()); self.assertIn('motionSec', s.html_report())
    def test_invalid_output(self):
        for p in [[1] * 8, [float('nan')] * 7, [-1] * 7, [0] * 7]:
            with self.assertRaises(ValueError): EmotionSession().add(p, 0, True)

class MotionLayer(unittest.TestCase):
    def run_kind(self, kind):
        m = ML.MotionExplainer()
        for f in range(8): r = m.update(ML.synthetic_patch(kind, f), f / 15.0)
        return r
    def test_reference_fixtures_current(self):
        fx = json.loads((ROOT / 'apps/shared/motion-fixtures.json').read_text(encoding='utf-8'))
        self.assertEqual(fx['keys'], ML.KEYS)
        self.assertEqual(fx['cases'], ML.fixtures(), 'regenerate apps/shared/motion-fixtures.json')
        android = ROOT / 'apps/android/app/src/test/resources/motion-fixtures.json'
        self.assertEqual(android.read_bytes(), (ROOT / 'apps/shared/motion-fixtures.json').read_bytes())
    def test_behaviour(self):
        still, head, mouth, brow = (self.run_kind(k) for k in ['still', 'head', 'mouth', 'brow'])
        self.assertLess(max(still['regions']), ML.MOVE)
        self.assertTrue(head['head_large']); self.assertLess(max(head['regions']), ML.MOVE)
        self.assertGreaterEqual(mouth['groups'][3], ML.MOVE); self.assertLess(mouth['groups'][0], ML.MOVE)
        self.assertGreaterEqual(brow['groups'][0], ML.MOVE); self.assertLess(brow['groups'][3], ML.MOVE)
        self.assertTrue(ML.is_micro(6, 'stable', mouth)); self.assertFalse(ML.is_micro(3, 'stable', mouth)); self.assertFalse(ML.is_micro(6, 'stable', still))
        self.assertTrue(ML.explain(6, 'stable', mouth).startswith('微动'))
        self.assertIn('符合常见的嘴角上扬', ML.explain(3, 'stable', mouth))
        self.assertIn('头部移动较大', ML.explain(3, 'stable', head))
        for r in (still, head, mouth, brow):
            self.assertTrue(all(math.isfinite(v) and 0 <= v <= 1 for v in r['regions']))
    def test_session_motion_columns(self):
        s = EmotionSession(); m = self.run_kind('mouth')
        s.add([0, 0, 0, 0, 0, 0, 1], 0, True, label=6, motion=m, micro=True)
        s.add(None, .5, True, motion=m)
        csv = s.csv(); self.assertIn('motion_brow_l', csv); self.assertIn('head_motion,micro', csv)
        self.assertEqual(s.motion_summary()['micro'], 1); self.assertNotIn('m', s.samples[1])
        self.assertIn('微动', s.narrative())
    def test_web_and_android_match_reference(self):
        out = subprocess.run(['node', str(ROOT / 'apps/v40/test_motion.mjs')], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr); self.assertIn('WEB_MOTION_MATCHES_REFERENCE', out.stdout)
        kt = (ROOT / 'apps/android/app/src/main/java/io/github/benjaminyy/fer/MotionExplainer.kt').read_text(encoding='utf-8')
        js = (ROOT / 'docs/motion.js').read_text(encoding='utf-8')
        for const in ['NOISE = 0.12', 'SAT = 1.2', 'MOVE = 0.25', 'HEAD_MAX = 6.0', 'TEX = 4.0', 'CLAMP = 3.0']:
            self.assertIn(const, kt, const); self.assertIn(const, js, const)

class Release40(unittest.TestCase):
    def test_versions_and_shared_template(self):
        self.assertIn('VERSION = "4.0"', (ROOT / 'apps/windows/emonexus.py').read_text(encoding='utf-8'))
        self.assertIn('version:"4.0"', (ROOT / 'docs/app.js').read_text(encoding='utf-8'))
        g = (ROOT / 'apps/android/app/build.gradle.kts').read_text(encoding='utf-8')
        self.assertIn('"4.0"', g); self.assertIn('40000 +', g)
        shared = (ROOT / 'apps/shared/report.html').read_bytes()
        for copy in ['docs/report.html', 'apps/windows/assets/report.html', 'apps/android/app/src/main/assets/report.html']:
            self.assertEqual((ROOT / copy).read_bytes(), shared, copy)
        html = (ROOT / 'docs/index.html').read_text(encoding='utf-8')
        self.assertNotIn('v=33', html); self.assertIn('releases/download/v4.0/', html); self.assertNotIn('releases/download/v3.3/', html)
    def test_single_model_untouched(self):
        raw = (ROOT / 'docs/model/v31/models/mbf/emotion.onnx').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), SHA)
        onnx = sorted(p.relative_to(ROOT / 'apps/v40/model').as_posix() for p in (ROOT / 'apps/v40/model').rglob('*.onnx'))
        self.assertEqual(onnx, ['models/mbf/emotion.onnx'])
        self.assertEqual((ROOT / 'apps/v40/model/models/mbf/emotion.onnx').read_bytes(), raw)
        for src in ['docs/motion.js', 'apps/windows/motion_layer.py', 'apps/android/app/src/main/java/io/github/benjaminyy/fer/MotionExplainer.kt']:
            t = (ROOT / src).read_text(encoding='utf-8')
            self.assertNotIn('.onnx', t, src); self.assertNotIn('.tflite', t, src)   # motion layer adds no model
    def test_android_identity_kept(self):
        g = (ROOT / 'apps/android/app/build.gradle.kts').read_text(encoding='utf-8')
        self.assertIn('applicationId = "io.github.benjaminyy.fer.v21"', g)
        self.assertIn('灵犀EmoNexus', (ROOT / 'apps/android/app/src/main/res/values/strings.xml').read_text(encoding='utf-8'))
        kt = (ROOT / 'apps/android/app/src/main/java/io/github/benjaminyy/fer/MainActivity.kt').read_text(encoding='utf-8')
        self.assertIn('eco_v32', kt); self.assertIn('motion_v40', kt)
        self.assertIn('xnnpack', (ROOT / 'apps/android/app/src/main/java/io/github/benjaminyy/fer/EmotionClassifier.kt').read_text(encoding='utf-8').lower())

if __name__ == '__main__': unittest.main()
