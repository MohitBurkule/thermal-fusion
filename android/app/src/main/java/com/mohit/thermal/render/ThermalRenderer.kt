package com.mohit.thermal.render

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/** Colour palettes as 256-entry ARGB lookup tables. */
enum class Palette(val label: String, private val stops: IntArray) {
    IRON("Iron", intArrayOf(0x000010, 0x2A0A6B, 0x8A1B8C, 0xD9402B, 0xF9A10F, 0xFDF6A0, 0xFFFFFF)),
    INFERNO("Inferno", intArrayOf(0x000004, 0x320A5E, 0x781C6D, 0xBB3755, 0xED6925, 0xFBB61A, 0xFCFFA4)),
    RAINBOW("Rainbow", intArrayOf(0x1E0A78, 0x1452D2, 0x10B4C8, 0x37D246, 0xF0E61E, 0xF5821E, 0xDC1E1E, 0xFFFFFF)),
    WHITE_HOT("White hot", intArrayOf(0x000000, 0xFFFFFF)),
    BLACK_HOT("Black hot", intArrayOf(0xFFFFFF, 0x000000)),
    ARCTIC("Arctic", intArrayOf(0x0A1A4A, 0x1E5AA0, 0x5AB4E6, 0xC8E6F5, 0xF5D278, 0xF0782D, 0xC81E1E));

    val lut: IntArray by lazy {
        IntArray(256) { i ->
            val t = i / 255f * (stops.size - 1)
            val k = min(stops.size - 2, floor(t).toInt()); val f = t - k
            val a = stops[k]; val b = stops[k + 1]
            fun ch(s: Int) = (((a shr s) and 0xFF) * (1 - f) + ((b shr s) and 0xFF) * f).toInt()
            Color.argb(255, ch(16), ch(8), ch(0))
        }
    }
}

/**
 * Turns a 256x192 temperature frame into an upscaled ARGB bitmap.
 * Upscaling is done in the *temperature domain* with Catmull-Rom bicubic interpolation, so
 * colour quantisation happens after interpolation (much smoother than stretching a coloured bitmap).
 * An optional edge-detail map (from the aligned RGB camera, see [EdgeFusion]) can be blended in
 * afterwards — the "MSX"-style detail enhancement.
 */
class ThermalRenderer(val w: Int = 256, val h: Int = 192) {
    var scale = 3
        set(v) { field = v.coerceIn(1, 6) }
    var rangeLo = Float.NaN   // manual range; NaN = auto
    var rangeHi = Float.NaN

    private var out: Bitmap? = null
    private var pixels = IntArray(0)
    private var up = FloatArray(0)

    data class Stats(val min: Float, val max: Float, val minIdx: Int, val maxIdx: Int, val center: Float, val lo: Float, val hi: Float)

    fun stats(c: FloatArray): Stats {
        var mn = Float.MAX_VALUE; var mx = -Float.MAX_VALUE; var mi = 0; var xi = 0
        for (i in c.indices) { val v = c[i]; if (v < mn) { mn = v; mi = i }; if (v > mx) { mx = v; xi = i } }
        val lo = if (rangeLo.isNaN()) mn else rangeLo
        val hi = if (rangeHi.isNaN()) mx else rangeHi
        return Stats(mn, mx, mi, xi, c[(h / 2) * w + w / 2], lo, max(hi, lo + 0.5f))
    }

    /** Bicubic (Catmull-Rom) upscale of the temperature field by [scale]. Separable, ~4M MACs at 3x. */
    fun upscale(c: FloatArray): FloatArray {
        val s = scale; val ow = w * s; val oh = h * s
        if (s == 1) return c
        val tmp = FloatArray(ow * h)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until ow) {
                val sx = (x + 0.5f) / s - 0.5f
                val ix = floor(sx).toInt(); val f = sx - ix
                tmp[y * ow + x] = cubic(c[row + clamp(ix - 1, w)], c[row + clamp(ix, w)], c[row + clamp(ix + 1, w)], c[row + clamp(ix + 2, w)], f)
            }
        }
        if (up.size != ow * oh) up = FloatArray(ow * oh)
        for (y in 0 until oh) {
            val sy = (y + 0.5f) / s - 0.5f
            val iy = floor(sy).toInt(); val f = sy - iy
            val r0 = clamp(iy - 1, h) * ow; val r1 = clamp(iy, h) * ow; val r2 = clamp(iy + 1, h) * ow; val r3 = clamp(iy + 2, h) * ow
            val o = y * ow
            for (x in 0 until ow) up[o + x] = cubic(tmp[r0 + x], tmp[r1 + x], tmp[r2 + x], tmp[r3 + x], f)
        }
        return up
    }

    /** Render [c] (W*H Celsius) → upscaled coloured bitmap. [detail] (same size as output, -1..1) adds edges. */
    fun render(c: FloatArray, palette: Palette, st: Stats, detail: FloatArray? = null, detailGain: Float = 0f): Bitmap {
        val t = upscale(c)
        val ow = w * scale; val oh = h * scale
        var bmp = out
        if (bmp == null || bmp.width != ow || bmp.height != oh) {
            bmp = Bitmap.createBitmap(ow, oh, Bitmap.Config.ARGB_8888); out = bmp; pixels = IntArray(ow * oh)
        }
        val lut = palette.lut
        val k = 255f / (st.hi - st.lo)
        val d = if (detail != null && detail.size == t.size && detailGain > 0f) detail else null
        for (i in 0 until ow * oh) {
            var v = (t[i] - st.lo) * k
            if (d != null) v += d[i] * detailGain * 255f
            pixels[i] = lut[if (v < 0f) 0 else if (v > 255f) 255 else v.toInt()]
        }
        bmp.setPixels(pixels, 0, ow, 0, 0, ow, oh)
        return bmp
    }

    private fun clamp(i: Int, n: Int) = if (i < 0) 0 else if (i >= n) n - 1 else i
    private fun cubic(p0: Float, p1: Float, p2: Float, p3: Float, t: Float): Float {
        val a = -0.5f * p0 + 1.5f * p1 - 1.5f * p2 + 0.5f * p3
        val b = p0 - 2.5f * p1 + 2f * p2 - 0.5f * p3
        val c = -0.5f * p0 + 0.5f * p2
        return ((a * t + b) * t + c) * t + p1
    }
}
