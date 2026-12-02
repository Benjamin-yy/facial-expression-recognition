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
        self.assertEqual(s.payload()["version"],"3.2")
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
if __name__=='__main__':unittest.main()
