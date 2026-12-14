import sys,unittest,math,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'apps/windows'))
from emotion_session import CLASSES,ZH,N,Stabilizer,EmotionSession,headline
class Contract(unittest.TestCase):
    def test_top_shares(self):
        s=EmotionSession()
        for i in range(4):s.add([0,0,0,1,0,0,0],i*.5,True,label=3)
        s.add([0,0,0,0,1,0,0],2.5,True,label=4)
        self.assertEqual([z for z,_ in s.top_shares()],["开心","悲伤"])
        self.assertAlmostEqual(s.top_shares()[0][1],.8)
        self.assertEqual(s.payload()["version"],"3.3")
    def test_seven_exact_labels(self):
        self.assertEqual(CLASSES,['anger','disgust','fear','happiness','sadness','surprise','neutral'])
        for k in range(7):
            p=[.02]*7;p[k]=.88
            i,state,q=Stabilizer().single(p)
            self.assertEqual(headline(i,state,q),ZH[k])
    def test_sampling_and_gap(self):
        s=EmotionSession();s.add([1,0,0,0,0,0,0],0,True);s.add(None,.5,True);s.add([0,0,0,1,0,0,0],1,True)
        self.assertEqual(s.summary()['label_switches'],0)
        self.assertIsNone(s.summary()['stability'])
    def test_mark_and_exports(self):
        s=EmotionSession();s.add([0,0,0,1,0,0,0],1.5,True);self.assertTrue(s.mark('开场'))
        d=s.payload();self.assertEqual(d['markers'][0]['t'],1.5)
        self.assertIn('happiness',s.csv());self.assertNotIn('contempt',s.csv())
        self.assertIn('变化路径',s.html_report());self.assertNotIn('__PAYLOAD__',s.html_report())
    def test_invalid_output(self):
        for p in [[1]*8,[float('nan')]*7,[-1]*7,[0]*7]:
            with self.assertRaises(ValueError):EmotionSession().add(p,0,True)
class Release33(unittest.TestCase):
    """3.3 is a UI release: same single model, same contract, versions bumped everywhere, report template shared."""
    def test_versions_and_shared_template(self):
        self.assertIn('VERSION = "3.3"',(ROOT/'apps/windows/emonexus.py').read_text(encoding='utf-8'))
        self.assertIn('version:"3.3"',(ROOT/'docs/app.js').read_text(encoding='utf-8'))
        self.assertIn('"3.3"',(ROOT/'apps/android/app/build.gradle.kts').read_text(encoding='utf-8'))
        shared=(ROOT/'apps/shared/report.html').read_bytes()
        for copy in ['docs/report.html','apps/windows/assets/report.html','apps/android/app/src/main/assets/report.html']:
            self.assertEqual((ROOT/copy).read_bytes(),shared,copy)
    def test_single_model_untouched(self):
        import hashlib
        raw=(ROOT/'docs/model/v31/models/mbf/emotion.onnx').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),'32bb1c7293e407c8814adbdf3557eb88587afefd2f5128f0c433405fa8a3f07c')
        onnx=sorted(p.relative_to(ROOT/'apps/v33/model').as_posix() for p in (ROOT/'apps/v33/model').rglob('*.onnx'))
        self.assertEqual(onnx,['models/mbf/emotion.onnx'])
        self.assertEqual((ROOT/'apps/v33/model/models/mbf/emotion.onnx').read_bytes(),raw)
    def test_android_identity_kept(self):
        g=(ROOT/'apps/android/app/build.gradle.kts').read_text(encoding='utf-8')
        self.assertIn('applicationId = "io.github.benjaminyy.fer.v21"',g)
        strings=(ROOT/'apps/android/app/src/main/res/values/strings.xml').read_text(encoding='utf-8')
        self.assertIn('灵犀EmoNexus',strings)
        kt=(ROOT/'apps/android/app/src/main/java/io/github/benjaminyy/fer/MainActivity.kt').read_text(encoding='utf-8')
        self.assertIn('eco_v32',kt)  # setting key kept so upgrades keep the user's choice
        cls=(ROOT/'apps/android/app/src/main/java/io/github/benjaminyy/fer/EmotionClassifier.kt').read_text(encoding='utf-8')
        self.assertIn('xnnpack',cls.lower())
if __name__=='__main__':unittest.main()
