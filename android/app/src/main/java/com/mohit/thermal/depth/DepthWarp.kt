package com.mohit.thermal.depth

import android.graphics.Bitmap
import android.graphics.Matrix
import com.mohit.thermal.align.Alignment
import com.mohit.thermal.render.Palette

/**
 * Per-pixel depth warp of the thermal image onto the camera view, with occlusion ("stereo shadow") handling.
 *
 * For each output pixel p (view grid) with inverse depth w(p) = 1/Z:
 *     q = M∞⁻¹ · (p − par · w(p))            q = thermal pixel,  par = parallax at 1 m (from the alignment)
 * Occlusion: a z-buffer over thermal pixels keeps the NEAREST surface landing on each; output pixels that are
 * farther than that surface are hidden from the thermal camera → transparent (or hatched if [showHidden]).
 */
class DepthWarp(val outW: Int = 270, val outH: Int = 360) {
    private val pixels = IntArray(outW * outH)
    private val qxs = FloatArray(outW * outH)
    private val qys = FloatArray(outW * outH)
    private val ws = FloatArray(outW * outH)
    private var bmp: Bitmap = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
    var hiddenFraction = 0f; private set

    /**
     * @param celsius oriented thermal frame tw x th
     * @param depth relative inverse depth, DepthEstimator.SIZE² over the whole camera frame (null = flat at [distM])
     * @param distM scene distance the median depth is mapped to (slider / Auto)
     */
    fun render(celsius: FloatArray, tw: Int, th: Int, lo: Float, hi: Float, palette: Palette,
               depth: FloatArray?, align: Alignment, distM: Float, showHidden: Boolean): Bitmap {
        val inf = align.matrix(outW.toFloat(), outH.toFloat(), tw, th, Float.POSITIVE_INFINITY)
        val inv = Matrix(); inf.invert(inv)
        val m = FloatArray(9); inv.getValues(m)
        val parX = align.parX * outW; val parY = align.parY * outH
        val baseW = if (distM.isInfinite() || distM <= 0f) 0f else 1f / distM
        // scale relative inverse depth so its median maps to 1/distM
        var med = 1f
        if (depth != null) {
            val s = FloatArray(1024); val step = depth.size / s.size
            for (i in s.indices) s[i] = depth[i * step]
            s.sort(); med = s[s.size / 2].coerceAtLeast(1e-3f)
        }
        val n = DepthEstimator.SIZE
        val zbuf = FloatArray(tw * th)          // max inverse depth (= nearest) landing on each thermal pixel
        for (y in 0 until outH) {
            val dy = ((y + 0.5f) / outH * n).toInt().coerceIn(0, n - 1) * n
            for (x in 0 until outW) {
                val i = y * outW + x
                val w = if (depth != null) (depth[dy + ((x + 0.5f) / outW * n).toInt().coerceIn(0, n - 1)] / med) * baseW else baseW
                val px = x + 0.5f - parX * w; val py = y + 0.5f - parY * w
                val qx = m[0] * px + m[1] * py + m[2]; val qy = m[3] * px + m[4] * py + m[5]
                qxs[i] = qx; qys[i] = qy; ws[i] = w
                val ix = qx.toInt(); val iy = qy.toInt()
                if (ix in 0 until tw && iy in 0 until th) { val k = iy * tw + ix; if (w > zbuf[k]) zbuf[k] = w }
            }
        }
        val lut = palette.lut; val k = 255f / (hi - lo)
        var hidden = 0; var inside = 0
        for (i in 0 until outW * outH) {
            val qx = qxs[i]; val qy = qys[i]
            if (qx < 0f || qy < 0f || qx >= tw - 1 || qy >= th - 1) { pixels[i] = 0; continue }
            inside++
            val x0 = qx.toInt(); val y0 = qy.toInt()
            val near = maxOf(zbuf[y0 * tw + x0], zbuf[y0 * tw + x0 + 1], zbuf[(y0 + 1) * tw + x0], zbuf[(y0 + 1) * tw + x0 + 1])
            if (depth != null && ws[i] < near * 0.94f) {        // farther than what the thermal camera sees here
                hidden++
                val xx = i % outW; val yy = i / outW
                pixels[i] = if (showHidden && ((xx + yy) / 3) % 2 == 0) 0x99404040.toInt() else 0
                continue
            }
            val fx = qx - x0; val fy = qy - y0; val o = y0 * tw + x0
            val t = (celsius[o] * (1 - fx) + celsius[o + 1] * fx) * (1 - fy) + (celsius[o + tw] * (1 - fx) + celsius[o + tw + 1] * fx) * fy
            val v = (t - lo) * k
            pixels[i] = lut[if (v < 0f) 0 else if (v > 255f) 255 else v.toInt()]
        }
        hiddenFraction = if (inside > 0) hidden.toFloat() / inside else 0f
        bmp.setPixels(pixels, 0, outW, 0, 0, outW, outH)
        return bmp
    }
}
