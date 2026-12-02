package io.github.benjaminyy.fer

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.RectF
import com.google.mlkit.vision.face.FaceLandmark
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.max

/** assets/model/config.json 的内容。换模型时只替换 assets/model/ 下的 emotion.onnx 与 config.json。 */
class ModelConfig(
    val inputs: List<Pair<String, Int>>,
    val output: String,
    val classes: List<String>,
    val classesZh: List<String>,
    val mean: FloatArray,
    val std: FloatArray,
    val cropScale: Float,
    val applySoftmax: Boolean,
    val modelFile: String,
    val align: String,          // "rotate" (v2.2: level eyes, square crop), "template" (v2.1 112px template), "none"
    val minConfidence: Float = 0.45f,
    val weakNeutral: Float = 0.25f,
    val emaAlpha: Float = 0.3f,
    val voteWindow: Int = 5,
    val hysteresis: Int = 3,
    val name: String = "",
    val ttaFlip: Boolean = false,
    val sha256: String = "",
    val androidAccelerators: List<String> = listOf("cpu"),
) {
    companion object {
        private val ZH = mapOf(
            "happiness" to "开心", "sadness" to "悲伤", "happy" to "开心", "sad" to "悲伤", "anger" to "生气", "angry" to "生气", "fear" to "恐惧",
            "surprise" to "惊讶", "disgust" to "厌恶", "neutral" to "平静",
        )

        private fun floats(o: JSONObject, key: String, def: FloatArray): FloatArray {
            val a = o.optJSONArray(key) ?: return def
            return FloatArray(a.length()) { a.getDouble(it).toFloat() }
        }

        fun load(ctx: Context, preset: String = "fast"): ModelConfig {
            val o = JSONObject(ctx.assets.open("model/$preset/config.json").bufferedReader(Charsets.UTF_8).use { it.readText() })
            val inputs = mutableListOf<Pair<String, Int>>()
            val arr = o.optJSONArray("inputs")
            if (arr != null) {
                for (i in 0 until arr.length()) {
                    val obj = arr.getJSONObject(i)
                    inputs += obj.getString("name") to obj.getInt("size")
                }
            } else {
                inputs += o.optString("input", "input_224") to o.optInt("size", 224)
            }
            val ca = o.getJSONArray("classes")
            val classes = List(ca.length()) { ca.getString(it) }
            require(classes == EmotionArt.CLASSES) { "Seven-class contract required" }
            val za = o.optJSONArray("classes_zh")
            val zh = if (za != null && za.length() == classes.size) List(za.length()) { za.getString(it) }
            else classes.map { ZH[it] ?: it }
            val alignRaw = o.opt("align")
            val align = when (alignRaw) { is String -> alignRaw; true -> "template"; else -> "none" }
            val g = o.optJSONObject("gate") ?: JSONObject()
            return ModelConfig(
                inputs, o.optString("output", "probs"), classes, zh,
                floats(o, "mean", floatArrayOf(0.485f, 0.456f, 0.406f)),
                floats(o, "std", floatArrayOf(0.229f, 0.224f, 0.225f)),
                o.optDouble("crop_scale", 1.15).toFloat(),
                o.optBoolean("apply_softmax", false),
                o.optString("model_file", "emotion.onnx"),
                align,
                g.optDouble("min_confidence", 0.45).toFloat(), g.optDouble("weak_neutral", 0.25).toFloat(),
                g.optDouble("ema_alpha", 0.3).toFloat(), g.optInt("vote_window", 5), g.optInt("hysteresis_frames", 3),
                o.optString("name", preset), o.optBoolean("tta_flip", false), o.optString("sha256",""),
                o.optJSONArray("android_accelerators")?.let { values -> List(values.length()) { values.getString(it) } } ?: listOf("cpu"),
            )
        }
    }
}

/** ONNX Runtime 表情分类器。只在同一个后台线程里使用；不用时 close() 释放内存。 */
class EmotionClassifier(ctx: Context, preset: String = "fast", accel: String = "cpu") : AutoCloseable {
    val cfg = ModelConfig.load(ctx, preset)
    private val env = OrtEnvironment.getEnvironment()
    private var session: OrtSession?
    private val inputs: List<Pair<String, Int>>
    private val output: String
    private val pixelBuffers = mutableMapOf<Int,IntArray>()
    private val floatBuffers = mutableMapOf<Int,FloatArray>()
    val provider: String

    init {
        val file = copyModel(ctx, "model/$preset/${cfg.modelFile}")
        val threads = max(1, minOf(4, Runtime.getRuntime().availableProcessors()))
        fun options(ep: String) = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            when (ep) {
                // XNNPACK has its own thread pool; keep ORT's pool at 1 so the two don't compete
                "xnnpack" -> { setIntraOpNumThreads(1); addXnnpack(mapOf("intra_op_num_threads" to threads.toString())) }
                "nnapi" -> { setIntraOpNumThreads(threads); addNnapi() }
                else -> setIntraOpNumThreads(threads)
            }
        }
        var created: OrtSession? = null
        var used = "CPU"
        val preferred = if (accel in cfg.androidAccelerators) accel else "cpu"
        for (ep in listOf(preferred, "cpu").distinct()) {
            android.util.Log.i("EmoNexusBench", "Creating ${cfg.name} on $ep")
            val opts = try { options(ep) } catch (e: Throwable) { null } ?: continue
            try {
                created = env.createSession(file.absolutePath, opts)
                used = when (ep) { "xnnpack" -> "XNNPACK"; "nnapi" -> "NNAPI"; else -> "CPU" }
                break
            } catch (e: Throwable) {
                android.util.Log.w("FER", "execution provider $ep unavailable, falling back", e)
            } finally { opts.close() }
        }
        val s = created ?: throw IllegalStateException("无法加载模型")
        session = s
        provider = used
        val names = s.inputNames.toList()
        inputs = if (cfg.inputs.all { it.first in names } || names.size != 1) cfg.inputs
        else listOf(names[0] to cfg.inputs[0].second)   // 配置里的输入名对不上时，用模型实际的输入名
        output = if (cfg.output in s.outputNames) cfg.output else s.outputNames.first()
    }

    /** 模型从 assets 复制到私有目录再加载，避免把整个模型读进 Java 堆（大模型时更省内存）。 */
    private fun copyModel(ctx: Context, asset: String): File {
        val resolved = File(asset).normalize().path
        val tag = resolved.replace('/', '_')
        val dst = File(ctx.filesDir, "$tag")
        val stamp = File(ctx.filesDir, "$tag.stamp")
        val pi = ctx.packageManager.getPackageInfo(ctx.packageName, 0)
        val want = "${pi.lastUpdateTime}:$resolved:${cfg.sha256}"
        if (!dst.exists() || !stamp.exists() || stamp.readText() != want) {
            val tmp = File(ctx.filesDir, "$tag.tmp")
            ctx.assets.open(resolved).use { inp -> tmp.outputStream().use { inp.copyTo(it, 1 shl 16) } }
            if (cfg.sha256.isNotEmpty()) {
                val digest = java.security.MessageDigest.getInstance("SHA-256")
                tmp.inputStream().use { stream ->
                    val buffer = ByteArray(1 shl 16)
                    while (true) { val n=stream.read(buffer); if(n<0) break; digest.update(buffer,0,n) }
                }
                require(digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) } == cfg.sha256) { "Model checksum mismatch" }
            }
            check(tmp.renameTo(dst)) { "Cannot install model asset" }
            stamp.writeText(want)
        }
        // Remove only obsolete bundled-model copies; user reports and custom files are untouched.
        // 3.2 ships one model only: drop the private copy of the retired 3.1 balanced (MobileViT) model.
        for (old in listOf("model_cmnet-affectnet7_emotion.onnx", "model_lowres_emotion.onnx", "model_models_mobilevit_emotion.onnx")) {
            File(ctx.filesDir,old).delete(); File(ctx.filesDir,old+".stamp").delete()
        }
        return dst
    }

    /** 正方形裁剪（中心=人脸框中心，边长=max(w,h)*cropScale，越界补黑），与网页版 docs/app.js 一致。 */
    private fun crop(src: Bitmap, box: RectF, size: Int, landmarks: List<FaceLandmark>): Bitmap {
        if (cfg.align == "rotate") {
            // v2.2: level the eyes, then square crop of side max(w,h)*crop_scale centred on the face box
            val byType = landmarks.associate { it.landmarkType to it.position }
            val eyes = listOfNotNull(byType[FaceLandmark.LEFT_EYE], byType[FaceLandmark.RIGHT_EYE]).sortedBy { it.x }
            if (eyes.size == 2) {
                val angle = Math.toDegrees(kotlin.math.atan2((eyes[1].y - eyes[0].y).toDouble(), (eyes[1].x - eyes[0].x).toDouble())).toFloat()
                if (kotlin.math.abs(angle) < 45f) {
                    val side = max(box.width(), box.height()) * cfg.cropScale
                    var stage = size
                    while (stage * 2 <= side && stage * 2 <= 1024) stage *= 2
                    val m = Matrix()
                    m.postTranslate(-box.centerX(), -box.centerY())
                    m.postRotate(-angle)
                    m.postScale(stage / side, stage / side)
                    m.postTranslate(stage / 2f, stage / 2f)
                    var out = Bitmap.createBitmap(stage, stage, Bitmap.Config.ARGB_8888)
                    Canvas(out).apply { drawColor(Color.BLACK); drawBitmap(src, m, Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)) }
                    while (out.width > size) {
                        val n = Bitmap.createScaledBitmap(out, out.width / 2, out.height / 2, true)
                        out.recycle(); out = n
                    }
                    return out
                }
            }
        }
        if (cfg.align == "template") {
            val byType = landmarks.associate { it.landmarkType to it.position }
            val eyes = listOfNotNull(byType[FaceLandmark.LEFT_EYE], byType[FaceLandmark.RIGHT_EYE]).sortedBy { it.x }
            val mouth = listOfNotNull(byType[FaceLandmark.MOUTH_LEFT], byType[FaceLandmark.MOUTH_RIGHT]).sortedBy { it.x }
            val nose = byType[FaceLandmark.NOSE_BASE]
            if (eyes.size == 2 && mouth.size == 2 && nose != null) {
                val points = eyes + listOf(nose) + mouth
                val target = listOf(PointF(38.2946f,51.6963f),PointF(73.5318f,51.5014f),PointF(56.0252f,71.7366f),PointF(41.5493f,92.3655f),PointF(70.7299f,92.2041f))
                    .map { PointF(it.x*size/112f,it.y*size/112f) }
                val sx=points.map { it.x }.average().toFloat();val sy=points.map { it.y }.average().toFloat()
                val dx=target.map { it.x }.average().toFloat();val dy=target.map { it.y }.average().toFloat()
                var denom=0f;var a=0f;var b=0f
                for(i in 0..4) {
                    val x=points[i].x-sx;val y=points[i].y-sy;val u=target[i].x-dx;val v=target[i].y-dy
                    denom+=x*x+y*y;a+=x*u+y*v;b+=x*v-y*u
                }
                if(denom>1f) {
                    a/=denom;b/=denom
                    val transform=Matrix().apply { setValues(floatArrayOf(a,-b,dx-a*sx+b*sy,b,a,dy-b*sx-a*sy,0f,0f,1f)) }
                    val aligned=Bitmap.createBitmap(size,size,Bitmap.Config.ARGB_8888)
                    Canvas(aligned).apply { drawColor(Color.BLACK);drawBitmap(src,transform,Paint(Paint.FILTER_BITMAP_FLAG)) }
                    return aligned
                }
            }
        }
        val side = max(box.width(), box.height()) * cfg.cropScale
        val x0 = box.centerX() - side / 2f
        val y0 = box.centerY() - side / 2f
        var stage = size
        while (stage * 2 <= side && stage * 2 <= 2048) stage *= 2   // 大幅缩小时分级减半，避免锯齿
        var out = Bitmap.createBitmap(stage, stage, Bitmap.Config.ARGB_8888)
        val c = Canvas(out)
        c.drawColor(Color.BLACK)
        val m = Matrix()
        m.setTranslate(-x0, -y0)
        m.postScale(stage / side, stage / side)
        c.drawBitmap(src, m, Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG))
        while (out.width > size) {
            val n = Bitmap.createScaledBitmap(out, out.width / 2, out.height / 2, true)
            out.recycle()
            out = n
        }
        return out
    }

    private fun predictOnce(flip: Boolean, src: Bitmap, box: RectF, landmarks: List<FaceLandmark> = emptyList()): FloatArray {
        val s = session ?: throw IllegalStateException("session closed")
        val tensors = mutableMapOf<String, OnnxTensor>()
        try {
            for ((name, size) in inputs) {
                val bmp = crop(src, box, size, landmarks)
                val n = size * size
                val px = pixelBuffers.getOrPut(size) { IntArray(n) }
                bmp.getPixels(px, 0, size, 0, 0, size, size)
                bmp.recycle()
                val data = floatBuffers.getOrPut(size) { FloatArray(3 * n) }
                for (j in 0 until n) {
                    val p = px[if(flip) (j / size) * size + (size - 1 - j % size) else j]
                    data[j] = (((p shr 16) and 0xFF) / 255f - cfg.mean[0]) / cfg.std[0]
                    data[n + j] = (((p shr 8) and 0xFF) / 255f - cfg.mean[1]) / cfg.std[1]
                    data[2 * n + j] = ((p and 0xFF) / 255f - cfg.mean[2]) / cfg.std[2]
                }
                tensors[name] = OnnxTensor.createTensor(env, FloatBuffer.wrap(data), longArrayOf(1, 3, size.toLong(), size.toLong()))
            }
            s.run(tensors, setOf(output)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val v = (res.get(output).get().value as Array<FloatArray>)[0]
                require(v.size == cfg.classes.size) { "Model output has wrong class count" }
                val p = v.copyOf()
                if (cfg.applySoftmax) {
                    val mx = p.max()
                    var sum = 0f
                    for (i in p.indices) { p[i] = exp(p[i] - mx); sum += p[i] }
                    for (i in p.indices) p[i] /= sum
                }
                require(p.all { it.isFinite() && it >= 0 } && p.sum() > 0f) { "Invalid model output" }
                val total = p.sum()
                for (i in p.indices) p[i] /= total
                return p
            }
        } finally {
            tensors.values.forEach { it.close() }
        }
    }

    fun predict(src: Bitmap, box: RectF, landmarks: List<FaceLandmark> = emptyList()): FloatArray {
        val p = predictOnce(false,src,box,landmarks)
        if (!cfg.ttaFlip) return p
        val q = predictOnce(true,src,box,landmarks)
        return FloatArray(p.size) { (p[it]+q[it])*.5f }
    }

    override fun close() {
        session?.close()
        session = null
        pixelBuffers.clear(); floatBuffers.clear()
    }
}
