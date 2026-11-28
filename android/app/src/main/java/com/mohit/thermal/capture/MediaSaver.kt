package com.mohit.thermal.capture

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import com.mohit.thermal.align.Alignment
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.DataOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Writes captures to shared storage (Pictures/ThermalFusion, Movies/ThermalFusion) so both streams
 * are always kept together and readable by other apps / a PC:
 *
 *  photo:  <ts>_rgb.jpg        full-resolution camera photo
 *          <ts>_fused.jpg      camera + aligned thermal overlay, as seen on screen
 *          <ts>_thermal.png    upscaled thermal image (palette)
 *  Documents/ThermalFusion/<ts>_thermal.tfr   raw per-pixel temperatures (see [ThermalStreamWriter]) + alignment JSON
 *  video:  Movies/ThermalFusion/<ts>_rgb.mp4 (CameraX)  +  Documents/ThermalFusion/<ts>_thermal.tfr (every frame, ns timestamps)
 *  pairs:  Documents/ThermalFusion/pairs/<session>/<n>_rgb.jpg + <n>_thermal.tfr  (dataset export)
 */
object MediaSaver {
    const val DIR = "ThermalFusion"
    fun stamp(): String = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    fun newPicture(ctx: Context, name: String, mime: String): Pair<Uri, OutputStream> = newFile(
        ctx, MediaStore.Images.Media.EXTERNAL_CONTENT_URI, Environment.DIRECTORY_PICTURES, name, mime)

    /** Non-media files (raw thermal, dataset pairs) — Android only allows these under Documents/ or Download/. */
    fun newRaw(ctx: Context, name: String, sub: String = "", mime: String = "application/octet-stream"): Pair<Uri, OutputStream> = newFile(
        ctx, MediaStore.Files.getContentUri("external"), Environment.DIRECTORY_DOCUMENTS, name, mime, sub)

    private fun newFile(ctx: Context, collection: Uri, root: String, name: String, mime: String, sub: String = ""): Pair<Uri, OutputStream> {
        val cv = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, mime)
            put(MediaStore.MediaColumns.RELATIVE_PATH, "$root/$DIR" + (if (sub.isEmpty()) "" else "/$sub"))
        }
        val uri = ctx.contentResolver.insert(collection, cv) ?: throw IllegalStateException("MediaStore insert failed: $name")
        val os = ctx.contentResolver.openOutputStream(uri) ?: throw IllegalStateException("open failed: $name")
        return uri to os
    }

    fun saveBitmap(ctx: Context, name: String, bmp: Bitmap, png: Boolean) {
        val (_, os) = newPicture(ctx, name, if (png) "image/png" else "image/jpeg")
        os.use { bmp.compress(if (png) Bitmap.CompressFormat.PNG else Bitmap.CompressFormat.JPEG, 95, it) }
    }

    /** Camera JPEG + thermal overlay composited with the live alignment (rendered at the JPEG's resolution). */
    fun fuse(rgbJpeg: ByteArray, rotationDeg: Int, thermal: Bitmap, tw: Int, th: Int, a: Alignment, z: Float, alpha: Float): Bitmap {
        val opts = BitmapFactory.Options().apply { inMutable = true }
        var rgb = BitmapFactory.decodeByteArray(rgbJpeg, 0, rgbJpeg.size, opts)
        if (rotationDeg != 0) rgb = Bitmap.createBitmap(rgb, 0, 0, rgb.width, rgb.height, Matrix().apply { postRotate(rotationDeg.toFloat()) }, true)
        val out = rgb.copy(Bitmap.Config.ARGB_8888, true)
        val c = Canvas(out)
        val m = a.matrix(out.width.toFloat(), out.height.toFloat(), tw, th, z)
        m.preScale(tw.toFloat() / thermal.width, th.toFloat() / thermal.height)
        c.drawBitmap(thermal, m, Paint(Paint.FILTER_BITMAP_FLAG).apply { this.alpha = (alpha * 255).toInt() })
        return out
    }
}

/**
 * Raw thermal stream file (.tfr):
 *   "TFR1" | u32 jsonLen | json (width, height, alignment, distance, units) |
 *   repeated frames: i64 timestampNanos (System.nanoTime, same clock as CameraX) | u16[w*h] codes, LE
 * Temperature °C = code / 64 - 50 (the camera's native encoding; lossless).
 */
class ThermalStreamWriter(os: OutputStream, w: Int, h: Int, meta: JSONObject) : AutoCloseable {
    private val out = DataOutputStream(BufferedOutputStream(os, 1 shl 20))
    private val buf = ByteBuffer.allocate(w * h * 2).order(ByteOrder.LITTLE_ENDIAN)
    var frames = 0; private set

    init {
        val j = meta.put("width", w).put("height", h).put("encoding", "u16 code; C = code/64 - 50")
            .put("clock", "System.nanoTime").toString().toByteArray()
        out.write("TFR1".toByteArray())
        out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(j.size).array())
        out.write(j)
    }

    @Synchronized fun write(tsNanos: Long, celsius: FloatArray) {
        buf.clear()
        for (v in celsius) buf.putShort(((v + 50f) * 64f).toInt().coerceIn(0, 65535).toShort())
        out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(tsNanos).array())
        out.write(buf.array())
        frames++
    }

    @Synchronized override fun close() = out.close()
}
