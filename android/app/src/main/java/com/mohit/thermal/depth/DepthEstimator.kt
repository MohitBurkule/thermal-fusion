package com.mohit.thermal.depth

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import org.tensorflow.lite.Interpreter
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipInputStream
import kotlin.concurrent.thread

/**
 * Monocular depth on the phone: Qualcomm AI Hub's LiteRT export of Depth-Anything-V2 (MIT licence).
 * Input 1x518x518x3 RGB float 0..1, output 1x518x518x1 RELATIVE inverse depth (bigger = nearer; scale/offset
 * unknown per frame). Parallax is linear in 1/Z, so we use it as  1/Z ≈ (d / median d) · (1 / sceneDistance).
 * The model (~99 MB) is downloaded once into app storage, not shipped in the APK.
 */
class DepthEstimator(private val ctx: Context) {
    companion object {
        const val SIZE = 518
        private const val TAG = "Depth"
        private const val URL_ZIP = "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/" +
            "depth_anything_v2/releases/v0.67.0/depth_anything_v2-tflite-float.zip"
    }

    /** "missing" | "downloading" | "ready" | "error: …" ; progress 0..1 while downloading. */
    val status = MutableStateFlow("missing")
    val progress = MutableStateFlow(0f)
    @Volatile var lastMs = 0L; private set
    /** "GPU" or "CPU" once loaded. */
    @Volatile var backend = ""; private set

    private val modelFile = File(ctx.filesDir, "depth_anything_v2.tflite")
    private var interp: Interpreter? = null
    private val input = ByteBuffer.allocateDirect(SIZE * SIZE * 3 * 4).order(ByteOrder.nativeOrder())
    private val output = ByteBuffer.allocateDirect(SIZE * SIZE * 4).order(ByteOrder.nativeOrder())
    private val px = IntArray(SIZE * SIZE)

    fun isDownloaded() = modelFile.exists() && modelFile.length() > 50_000_000

    /** Loads the model, downloading it first if needed (background thread). */
    fun prepare() {
        if (status.value == "downloading" || interp != null) return
        thread(name = "depth-prepare") {
            try {
                if (!isDownloaded()) download()
                interp = tryGpu() ?: Interpreter(modelFile, Interpreter.Options().apply { setNumThreads(4); setUseXNNPACK(true) })
                    .also { backend = "CPU" }
                status.value = "ready"
            } catch (e: Exception) {
                Log.e(TAG, "prepare failed", e)
                status.value = "error: ${e.message}"
            }
        }
    }

    /** GPU delegate (much faster on Pixel); null if unsupported → caller falls back to CPU. */
    private fun tryGpu(): Interpreter? = try {
        val compat = org.tensorflow.lite.gpu.CompatibilityList()
        if (!compat.isDelegateSupportedOnThisDevice) null else {
            val gpuOpts = compat.bestOptionsForThisDevice.apply { setPrecisionLossAllowed(true) }   // fp16 math
            Interpreter(modelFile, Interpreter.Options().addDelegate(org.tensorflow.lite.gpu.GpuDelegate(gpuOpts)))
                .also { backend = "GPU" }
        }
    } catch (e: Throwable) {
        Log.w(TAG, "GPU delegate unavailable, using CPU", e); null
    }

    private fun download() {
        status.value = "downloading"; progress.value = 0f
        val tmp = File(ctx.filesDir, "depth.tmp")
        val c = URL(URL_ZIP).openConnection() as HttpURLConnection
        c.connectTimeout = 20000; c.readTimeout = 60000
        if (c.responseCode !in 200..299) throw IllegalStateException("HTTP ${c.responseCode}")
        val total = c.contentLengthLong
        ZipInputStream(c.inputStream.buffered(1 shl 16)).use { zip ->
            var read = 0L
            while (true) {
                val e = zip.nextEntry ?: break
                if (!e.name.endsWith(".tflite")) continue
                tmp.outputStream().use { out ->
                    val buf = ByteArray(1 shl 16)
                    while (true) {
                        val n = zip.read(buf); if (n < 0) break
                        out.write(buf, 0, n); read += n
                        if (total > 0) progress.value = (read.toFloat() / (total * 1.08f)).coerceAtMost(0.99f)
                    }
                }
                break
            }
        }
        if (tmp.length() < 50_000_000) { tmp.delete(); throw IllegalStateException("model download incomplete") }
        tmp.renameTo(modelFile); progress.value = 1f
    }

    /**
     * Relative inverse depth for an upright (portrait) camera frame. Returns SIZE*SIZE floats (row-major,
     * covering the whole frame), or null if the model isn't ready.
     */
    @Synchronized fun estimate(frame: Bitmap): FloatArray? {
        val it = interp ?: return null
        val t0 = System.nanoTime()
        val b = if (frame.width == SIZE && frame.height == SIZE) frame else Bitmap.createScaledBitmap(frame, SIZE, SIZE, true)
        b.getPixels(px, 0, SIZE, 0, 0, SIZE, SIZE)
        input.rewind()
        for (p in px) {
            input.putFloat(((p shr 16) and 0xFF) / 255f)
            input.putFloat(((p shr 8) and 0xFF) / 255f)
            input.putFloat((p and 0xFF) / 255f)
        }
        input.rewind(); output.rewind()
        it.run(input, output)
        output.rewind()
        val d = FloatArray(SIZE * SIZE)
        output.asFloatBuffer().get(d)
        lastMs = (System.nanoTime() - t0) / 1_000_000
        return d
    }
}
