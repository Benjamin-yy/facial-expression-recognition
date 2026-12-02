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
}
