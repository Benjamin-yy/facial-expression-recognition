import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"windows"))
from emotion_session import EmotionSession, CLASSES

class SessionTests(unittest.TestCase):
    def test_photo_and_exact_classes(self):
        log=EmotionSession("photo","test")
        log.add([0,0,0,1,0,0,0],0,True)
        s=log.summary()
        self.assertEqual(CLASSES,["anger","disgust","fear","happiness","sadness","surprise","neutral"])
        self.assertEqual(s["dominant"],"happiness");self.assertEqual(s["confidence"],1)
        self.assertIsNone(s["stability"])
        self.assertEqual(json.loads(json.dumps(log.payload()))["summary"]["samples"],1)
        self.assertIn("七维表情分布",log.html_report())
    def test_missing_face_does_not_create_switch(self):
        log=EmotionSession()
        log.add([1,0,0,0,0,0,0],0)
        log.add(None,.5)
        log.add([0,0,0,0,0,0,1],1)
        self.assertEqual(log.summary()["switches"],0)
        self.assertEqual(log.summary()["samples"],2)
        self.assertIsNone(log.summary()["stability"])
    def test_switch_and_stability(self):
        log=EmotionSession()
        log.add([1,0,0,0,0,0,0],0)
        self.assertFalse(log.add([0,0,0,0,0,0,1],.1))
        log.add([0,0,0,0,0,0,1],.5)
        self.assertEqual(log.summary()["switches"],1)
        self.assertEqual(log.summary()["stability"],0)
        self.assertAlmostEqual(sum(log.summary()["means"]),1)
    def test_invalid_model_output_is_rejected(self):
        for p in [[0]*7,[1]*8,[math.nan]*7,[-1,1,1,1,1,1,1]]:
            with self.assertRaises(ValueError):EmotionSession().add(p,0)
    def test_html_escapes_model_metadata(self):
        log=EmotionSession(model="<script>alert(1)</script>")
        self.assertNotIn("<script>",log.html_report())
        self.assertIn("&lt;script&gt;",log.html_report())

if __name__=="__main__":unittest.main()
