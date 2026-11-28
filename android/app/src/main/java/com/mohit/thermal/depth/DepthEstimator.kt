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
import java.nio.FloatBuffer
import kotlin.concurrent.thread

/**
 * Monocular METRIC depth on the phone: Depth-Anything-V2 Metric-Indoor-Small (Apache-2.0), exported to ONNX at
 * 210x280 (portrait 3:4; ~1.8x faster than 280x378 with 0.98 structural agreement — lower breaks the ViT).
 * Output is depth in metres (280 rows x 210 cols). This export reads ~1.48x farther than the full-res model the
 * calibration was built with → [SCALE] (0.676, measured over 23 images).
 * The model (~99 MB) is downloaded once from the repo's `models-1` release, not shipped in the APK.
 */
class DepthEstimator(private val ctx: Context) {
    companion object {
        const val W = 210
        const val H = 280
        const val SCALE = 0.676f
        private const val TAG = "Depth"
        private const val URL_MODEL =
            "https://github.com/MohitBurkule/thermal-fusion/releases/download/models-1/da2_metric_210x280.onnx"
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
    }

    /** "missing" | "downloading" | "ready" | "error: …" ; progress 0..1 while downloading. */
    val status = MutableStateFlow("missing")
    val progress = MutableStateFlow(0f)
    @Volatile var lastMs = 0L; private set
    @Volatile var backend = ""; private set
    @Volatile var backendErrors = ""; private set

    private val modelFile = File(ctx.filesDir, "da2_metric_210x280.onnx")
    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private val chw = FloatArray(3 * W * H)
    private val px = IntArray(W * H)

    fun isDownloaded() = modelFile.exists() && modelFile.length() > 50_000_000

    fun prepare() {
        if (status.value == "downloading" || session != null) return
        thread(name = "depth-prepare") {
            try {
                if (!isDownloaded()) download()
                val e = OrtEnvironment.getEnvironment()
                val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
                // Try accelerators in order; record why each one failed so Settings can show it.
                val errs = mutableListOf<String>()
                fun opts(f: OrtSession.SessionOptions.() -> Unit) = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT); f()
                }
                // NNAPI was tried in build 12/13: >20 s compile on Pixel 10 and it kept the CPU busy afterwards → not used.
                session = null
                    ?: runCatching {
                        status.value = "loading (XNNPACK)"
                        // ALL_OPT fuses nodes into forms XNNPACK rejects ("Invalid model. Node input …") → BASIC_OPT
                        e.createSession(modelFile.absolutePath, OrtSession.SessionOptions().apply {
                            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
                            setIntraOpNumThreads(1); addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                        }).also { backend = "XNNPACK×$threads" }
                    }.onFailure { errs += "XNNPACK: ${it.message?.take(80)}" }.getOrNull()
                    ?: run { status.value = "loading (CPU)"; e.createSession(modelFile.absolutePath, opts { setIntraOpNumThreads(threads) }).also { backend = "CPU×$threads" } }
                backendErrors = errs.joinToString("; ")
                env = e
                status.value = "ready"
            } catch (t: Throwable) {
                Log.e(TAG, "prepare failed", t)
                status.value = "error: ${t.message}"
            }
        }
    }

    private fun download() {
        status.value = "downloading"; progress.value = 0f
        val tmp = File(ctx.filesDir, "depth.tmp")
        var c = URL(URL_MODEL).openConnection() as HttpURLConnection
        c.instanceFollowRedirects = true; c.connectTimeout = 20000; c.readTimeout = 60000
        if (c.responseCode !in 200..299) throw IllegalStateException("HTTP ${c.responseCode}")
        val total = c.contentLengthLong
        c.inputStream.use { inp ->
            tmp.outputStream().use { out ->
                val buf = ByteArray(1 shl 16); var read = 0L
                while (true) {
                    val n = inp.read(buf); if (n < 0) break
                    out.write(buf, 0, n); read += n
                    if (total > 0) progress.value = (read.toFloat() / total).coerceAtMost(0.99f)
                }
            }
        }
        if (tmp.length() < 50_000_000) { tmp.delete(); throw IllegalStateException("model download incomplete") }
        File(ctx.filesDir, "depth_anything_v2.tflite").delete()     // older models, no longer used
        File(ctx.filesDir, "da2_metric_280x378.onnx").delete()
        tmp.renameTo(modelFile); progress.value = 1f
    }

    /** Metric depth (metres, already scaled by [SCALE]) for an upright portrait frame: H rows x W cols, or null. */
    @Synchronized fun estimate(frame: Bitmap): FloatArray? {
        val s = session ?: return null; val e = env ?: return null
        val t0 = System.nanoTime()
        val b = if (frame.width == W && frame.height == H) frame else Bitmap.createScaledBitmap(frame, W, H, true)
        b.getPixels(px, 0, W, 0, 0, W, H)
        val plane = W * H
        for (i in 0 until plane) {
            val p = px[i]
            chw[i] = (((p shr 16) and 0xFF) / 255f - MEAN[0]) / STD[0]
            chw[plane + i] = (((p shr 8) and 0xFF) / 255f - MEAN[1]) / STD[1]
            chw[2 * plane + i] = ((p and 0xFF) / 255f - MEAN[2]) / STD[2]
        }
        OnnxTensor.createTensor(e, FloatBuffer.wrap(chw), longArrayOf(1, 3, H.toLong(), W.toLong())).use { input ->
            s.run(mapOf("image" to input)).use { out ->
                @Suppress("UNCHECKED_CAST")
                val arr = (out[0].value as Array<Array<FloatArray>>)[0]
                val d = FloatArray(plane)
                for (y in 0 until H) for (x in 0 until W) d[y * W + x] = arr[y][x] * SCALE
                lastMs = (System.nanoTime() - t0) / 1_000_000
                return d
            }
        }
    }
}
