package io.github.benjaminyy.fer

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.RectF
import android.os.Build
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class ModelRuntimeTest {
    @Test fun exactBundledModelOnAndroidRuntime() {
        val context=ApplicationProvider.getApplicationContext<Context>()
        val allFixtures=JSONObject(context.assets.open("model/native-fixtures.json").bufferedReader().use { it.readText() })
        val image=Bitmap.createBitmap(128,128,Bitmap.Config.ARGB_8888)
        val box=RectF(32f,32f,96f,96f)
        // 3.2 ships exactly one model: the 3.1 fast MobileFaceNet file.
        assertArrayEquals(arrayOf("mbf"),context.assets.list("model/models"))
        assertFalse(context.assets.list("model")!!.contains("balanced"))
        assertEquals("32bb1c7293e407c8814adbdf3557eb88587afefd2f5128f0c433405fa8a3f07c",ModelConfig.load(context,"fast").sha256)
        for (preset in listOf("fast")) for (accelerator in listOf("cpu","xnnpack")) {
            val fixtures=allFixtures.getJSONArray(preset)
            EmotionClassifier(context,preset,accelerator).use { model ->
                assertEquals("CPU",model.provider)
                assertEquals(listOf("anger","disgust","fear","happiness","sadness","surprise","neutral"),model.cfg.classes)
                for(i in 0 until fixtures.length()) {
                    val f=fixtures.getJSONObject(i);val rgb=f.getJSONArray("rgb")
                    image.eraseColor(Color.rgb(rgb.getInt(0),rgb.getInt(1),rgb.getInt(2)))
                    val actual=model.predict(image,box)
                    val ref=f.getJSONArray("probs")
                    val expected=FloatArray(7) { ref.getDouble(it).toFloat() }
                    assertEquals(7,actual.size)
                    assertTrue(actual.all { it.isFinite() && it>=0 })
                    assertEquals(1f,actual.sum(),.001f)
                    assertArrayEquals(expected,actual,.005f)
                }
                val elapsed=mutableListOf<Double>()
                repeat(40) { n ->
                    val start=System.nanoTime();model.predict(image,box)
                    if(n>=5)elapsed.add((System.nanoTime()-start)/1e6)
                }
                elapsed.sort()
                android.util.Log.i("EmoNexusBench",JSONObject().put("preset",preset).put("provider",model.provider)
                    .put("median_ms",elapsed[elapsed.size/2]).put("p95_ms",elapsed[(elapsed.size*.95).toInt()])
                    .put("device",Build.MODEL).put("abi",Build.SUPPORTED_ABIS.joinToString())
                    .put("scope","Android x86 emulator, synthetic pixels; not physical-phone performance or accuracy").toString())
            }
        }
        image.recycle()
    }

    /** 4.0: the motion layer gives finite values on synthetic moving frames and does not noticeably slow the model. */
    @Test fun motionLayerOnSyntheticMovingFrames() {
        val context=ApplicationProvider.getApplicationContext<Context>()
        fun frame(kind: String, f: Int): Bitmap {
            val p=MotionExplainer.syntheticPatch(kind,f)
            val small=Bitmap.createBitmap(64,64,Bitmap.Config.ARGB_8888)
            for(y in 0 until 64)for(x in 0 until 64){val g=p[y*64+x].toInt().coerceIn(0,255);small.setPixel(x,y,Color.rgb(g,g,g))}
            val big=Bitmap.createScaledBitmap(small,160,160,true);small.recycle();return big   // eyes at (50,60) and (110,60)
        }
        val eyes=floatArrayOf(50f,60f,110f,60f)
        val patch=MotionPatch()
        for(kind in listOf("still","mouth","head")) {
            val m=MotionExplainer();var r=m.result()
            for(f in 0 until 8){val b=frame(kind,f);r=m.update(patch.sample(b,eyes),f/15.0);b.recycle()}
            assertTrue(kind,r.ready);assertTrue(kind,r.regions.all{it.isFinite()&&it>=0&&it<=1});assertTrue(r.head.isFinite())
            if(kind=="mouth")assertTrue("mouth motion must be found: "+r.groups.toList(),r.groups[3]>=MotionExplainer.MOVE&&r.groups[3]>r.groups[0])
            if(kind=="still")assertTrue("still face must stay quiet: "+r.regions.toList(),r.regions.max()<MotionExplainer.MOVE)
            android.util.Log.i("EmoNexusBench",JSONObject().put("motion_case",kind).put("groups",JSONArray(r.groups.toList())).put("head",r.head).toString())
        }
        val frames=(0 until 8).map{frame("mouth",it)}
        EmotionClassifier(context,"fast","cpu").use { model ->
            val box=RectF(30f,30f,130f,130f)
            val plain=mutableListOf<Double>();val withMotion=mutableListOf<Double>();val motionOnly=mutableListOf<Double>()
            val m=MotionExplainer()
            repeat(5){model.predict(frames[0],box)}
            for(n in 0 until 60){
                val b=frames[n%8]
                var t=System.nanoTime();model.predict(b,box);plain.add((System.nanoTime()-t)/1e6)
                t=System.nanoTime();model.predict(b,box);val mid=System.nanoTime()
                val r=m.update(patch.sample(b,eyes),n/15.0);val end=System.nanoTime()
                withMotion.add((end-t)/1e6);motionOnly.add((end-mid)/1e6)
                assertTrue(r.regions.all{it.isFinite()})
            }
            plain.sort();withMotion.sort();motionOnly.sort()
            val pm=plain[plain.size/2];val wm=withMotion[withMotion.size/2];val mm=motionOnly[motionOnly.size/2]
            android.util.Log.i("EmoNexusBench",JSONObject().put("motion_ms_median",mm).put("motion_ms_p95",motionOnly[(motionOnly.size*.95).toInt()])
                .put("predict_ms_median",pm).put("predict_plus_motion_ms_median",wm).put("device",Build.MODEL)
                .put("scope","Android x86 emulator, synthetic frames, 64x64 patch LK flow; not physical-phone performance").toString())
            assertTrue("motion layer too slow: motion $mm ms vs model $pm ms",mm<maxOf(4.0,.35*pm))
        }
        frames.forEach{it.recycle()};patch.close()
    }
}
