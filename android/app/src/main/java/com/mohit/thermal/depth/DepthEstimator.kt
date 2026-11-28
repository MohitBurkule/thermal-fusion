package com.mohit.thermal.depth

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.concurrent.thread

/**
 * Hybrid on-device depth:
 *  • ZipDepth (6.1M-param CNN, MIT, github.com/fabiotosi92/ZipDepth) runs on EVERY frame at 288x384 → relative
 *    inverse depth d (~3.5x cheaper than Depth-Anything at 210x280, 0.92 agreement on our pairs).
 *  • Depth-Anything-V2 Metric-Indoor-Small runs every [ANCHOR_MS] in the background at 210x280 → metres; each run
 *    refits the per-scene conversion 1/Z = a·d + b (the scale varies ~2.5x between scenes, so it must be live).
 * Output of [estimate]: metric depth in metres, H rows x W cols (288x384 grid).
 * Models are downloaded once from the repo's models-1 release.
 */
class DepthEstimator(private val ctx: Context) {
    companion object {
        const val W = 288
        const val H = 384
        private const val DA_W = 210
        private const val DA_H = 280
        private const val DA_SCALE = 0.676f          // 210x280 DA2 vs full-res reference (calibration was built on that)
        private const val ANCHOR_MS = 2000L
        private const val TAG = "Depth"
        private const val BASE = "https://github.com/MohitBurkule/thermal-fusion/releases/download/models-1/"
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
    }

    val status = MutableStateFlow("missing")
    val progress = MutableStateFlow(0f)
    @Volatile var lastMs = 0L; private set
    @Volatile var backend = ""; private set
    @Volatile var backendErrors = ""; private set
    @Volatile var anchorMs = 0L; private set

    private val zipFile = File(ctx.filesDir, "zipdepth_288x384.onnx")
    private val zipTflite = File(ctx.filesDir, "zipdepth_288x384_float16.tflite")
    private var gpu: org.tensorflow.lite.Interpreter? = null          // ZipDepth on the GPU (LiteRT GPU delegate)
    @Volatile private var gpuTried = false                         // GPU delegate must live on the thread that runs it
    private var cpuThreads = 4
    private val gpuIn = ByteBuffer.allocateDirect(W * H * 3 * 4).order(ByteOrder.nativeOrder())
    private val gpuOut = ByteBuffer.allocateDirect(W * H * 4).order(ByteOrder.nativeOrder())
    private val daFile = File(ctx.filesDir, "da2_metric_210x280.onnx")
    private var env: OrtEnvironment? = null
    private var zip: OrtSession? = null
    private var da: OrtSession? = null
    private val zipIn = FloatArray(3 * W * H)
    private val px = IntArray(W * H)

    // live conversion 1/Z = a·d + b  (initial values: global fit over 77 indoor scenes)
    @Volatile private var a = 7.81f
    @Volatile private var b = 0.215f
    @Volatile private var lastAnchor = 0L
    @Volatile private var anchorBusy = false

    fun prepare() {
        if (status.value == "downloading" || zip != null) return
        thread(name = "depth-prepare") {
            try {
                listOf(zipTflite to "zipdepth_288x384_float16.tflite", zipFile to "zipdepth_288x384.onnx", daFile to "da2_metric_210x280.onnx")
                    .forEachIndexed { i, (f, name) -> if (!(f.exists() && f.length() > 5_000_000)) download(BASE + name, f, i, 3) }
                listOf("depth_anything_v2.tflite", "da2_metric_280x378.onnx").forEach { File(ctx.filesDir, it).delete() }
                status.value = "loading"
                val e = OrtEnvironment.getEnvironment()
                val n = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
                fun opts(t: Int) = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT); setIntraOpNumThreads(t)
                }
                env = e
                zip = e.createSession(zipFile.absolutePath, opts(n))
                da = e.createSession(daFile.absolutePath, opts(2))      // background anchor: leave cores for ZipDepth
                cpuThreads = n
                backend = "ZipDepth CPU×$n + DA2 anchor"          // GPU is set up on the camera thread (first frame)
                status.value = "ready"
            } catch (t: Throwable) {
                Log.e(TAG, "prepare failed", t); status.value = "error: ${t.message}"
            }
        }
    }

    /** ZipDepth (fp16 TFLite) on the GPU via the LiteRT GPU delegate; null (+ reason) if the GPU refuses. */
    private fun tryGpu(): org.tensorflow.lite.Interpreter? = try {
        val compat = org.tensorflow.lite.gpu.CompatibilityList()
        if (!compat.isDelegateSupportedOnThisDevice) { backendErrors = "GPU: delegate reports this device unsupported"; null }
        else {
            val o = compat.bestOptionsForThisDevice.apply { setPrecisionLossAllowed(true) }
            org.tensorflow.lite.Interpreter(zipTflite, org.tensorflow.lite.Interpreter.Options().addDelegate(org.tensorflow.lite.gpu.GpuDelegate(o)))
                .also { it.run(gpuIn.apply { rewind() }, gpuOut.apply { rewind() }) }      // warm-up compiles GPU kernels now
        }
    } catch (t: Throwable) {
        Log.w(TAG, "GPU delegate failed", t); backendErrors = "GPU: ${(t.cause ?: t).message?.take(120)}"; null
    }

    private fun download(url: String, dst: File, i: Int, n: Int) {
        status.value = "downloading"
        val tmp = File(ctx.filesDir, dst.name + ".tmp")
        val c = URL(url).openConnection() as HttpURLConnection
        c.instanceFollowRedirects = true; c.connectTimeout = 20000; c.readTimeout = 60000
        if (c.responseCode !in 200..299) throw IllegalStateException("HTTP ${c.responseCode} for ${dst.name}")
        val total = c.contentLengthLong
        c.inputStream.use { inp -> tmp.outputStream().use { out ->
            val buf = ByteArray(1 shl 16); var read = 0L
            while (true) {
                val k = inp.read(buf); if (k < 0) break
                out.write(buf, 0, k); read += k
                if (total > 0) progress.value = ((i + read.toFloat() / total) / n).coerceAtMost(0.99f)
            }
        } }
        if (tmp.length() < 5_000_000) { tmp.delete(); throw IllegalStateException("${dst.name} download incomplete") }
        tmp.renameTo(dst)
    }

    /** Metric depth (m) for an upright portrait frame on the W x H grid, or null if not ready. */
    fun estimate(frame: Bitmap): FloatArray? {
        val s = zip ?: return null; val e = env ?: return null
        val t0 = System.nanoTime()
        val bmp = Bitmap.createScaledBitmap(frame, W, H, true)
        bmp.getPixels(px, 0, W, 0, 0, W, H)
        val plane = W * H
        if (!gpuTried) {
            gpuTried = true; gpu = tryGpu()
            backend = (if (gpu != null) "ZipDepth GPU" else "ZipDepth CPU×$cpuThreads") + " + DA2 anchor"
        }
        val g = gpu
        val d: FloatArray = if (g != null) {
            gpuIn.rewind()                                          // NHWC, plain 0..1 RGB (normalised inside the model)
            for (p in px) { gpuIn.putFloat(((p shr 16) and 0xFF) / 255f); gpuIn.putFloat(((p shr 8) and 0xFF) / 255f); gpuIn.putFloat((p and 0xFF) / 255f) }
            gpuIn.rewind(); gpuOut.rewind()
            g.run(gpuIn, gpuOut)
            gpuOut.rewind(); FloatArray(plane).also { gpuOut.asFloatBuffer().get(it) }
        } else {
            for (i in 0 until plane) {                              // ZipDepth normalises internally: plain 0..1 RGB
                val p = px[i]
                zipIn[i] = ((p shr 16) and 0xFF) / 255f
                zipIn[plane + i] = ((p shr 8) and 0xFF) / 255f
                zipIn[2 * plane + i] = (p and 0xFF) / 255f
            }
            OnnxTensor.createTensor(e, FloatBuffer.wrap(zipIn), longArrayOf(1, 3, H.toLong(), W.toLong())).use { inp ->
                s.run(mapOf("image" to inp)).use { out -> (out[0] as OnnxTensor).floatBuffer.let { fb -> FloatArray(plane).also { fb.get(it) } } }
            }
        }
        val now = System.currentTimeMillis()
        if (!anchorBusy && now - lastAnchor > ANCHOR_MS) {
            anchorBusy = true; lastAnchor = now
            anchor(frame.copy(Bitmap.Config.ARGB_8888, false), d.copyOf())
        }
        val aa = a; val bb = b
        val z = FloatArray(plane) { 1f / (aa * d[it] + bb).coerceAtLeast(1f / 30f) }
        lastMs = (System.nanoTime() - t0) / 1_000_000
        return z
    }

    /** Background: metric DA2 on this frame → least-squares fit of 1/Z against ZipDepth's d on a sparse grid. */
    private fun anchor(frame: Bitmap, d: FloatArray) = thread(name = "depth-anchor") {
        try {
            val s = da ?: return@thread; val e = env ?: return@thread
            val t0 = System.nanoTime()
            val bmp = Bitmap.createScaledBitmap(frame, DA_W, DA_H, true)
            val p = IntArray(DA_W * DA_H); bmp.getPixels(p, 0, DA_W, 0, 0, DA_W, DA_H)
            val pl = DA_W * DA_H; val x = FloatArray(3 * pl)
            for (i in 0 until pl) {
                val c = p[i]
                x[i] = (((c shr 16) and 0xFF) / 255f - MEAN[0]) / STD[0]
                x[pl + i] = (((c shr 8) and 0xFF) / 255f - MEAN[1]) / STD[1]
                x[2 * pl + i] = ((c and 0xFF) / 255f - MEAN[2]) / STD[2]
            }
            val z = OnnxTensor.createTensor(e, FloatBuffer.wrap(x), longArrayOf(1, 3, DA_H.toLong(), DA_W.toLong())).use { inp ->
                s.run(mapOf("image" to inp)).use { out -> (out[0] as OnnxTensor).floatBuffer.let { fb -> FloatArray(pl).also { fb.get(it) } } }
            }
            var n = 0; var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
            for (yy in 4 until DA_H - 4 step 4) for (xx in 4 until DA_W - 4 step 4) {
                val zm = z[yy * DA_W + xx] * DA_SCALE; if (zm < 0.15f || zm > 30f) continue
                val dz = d[(yy * H / DA_H) * W + (xx * W / DA_W)].toDouble()
                val iy = 1.0 / zm
                n++; sx += dz; sy += iy; sxx += dz * dz; sxy += dz * iy
            }
            val den = n * sxx - sx * sx
            if (n > 100 && den > 1e-12) {
                val na = ((n * sxy - sx * sy) / den).toFloat(); val nb = ((sy - na * sx) / n).toFloat()
                if (na > 0f) { a = 0.5f * a + 0.5f * na; b = 0.5f * b + 0.5f * nb }
            }
            anchorMs = (System.nanoTime() - t0) / 1_000_000
        } catch (t: Throwable) {
            Log.w(TAG, "anchor failed", t); backendErrors = "anchor: ${t.message?.take(80)}"
        } finally { anchorBusy = false }
    }
}
