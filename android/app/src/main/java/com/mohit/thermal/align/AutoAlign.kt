package com.mohit.thermal.align

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Finds the subject distance (→ parallax) that best lines thermal edges up with camera edges.
 * The rig is rigid, so pose is fixed by calibration and distance is the only free parameter:
 * a 1-D search over ~40 candidates, scoring normalised cross-correlation of gradient magnitudes
 * (edges of warm objects coincide with visible edges far more often than intensities do).
 */
object AutoAlign {
    val CANDIDATES: FloatArray = run {
        val l = mutableListOf<Float>()
        var z = 0.2f
        while (z < 12f) { l += z; z *= 1.12f }
        l += Float.POSITIVE_INFINITY
        l.toFloatArray()
    }

    /**
     * @param luma camera luminance, [lw] x [lh], covering exactly the preview box (portrait, full 3:4 FOV)
     * @param celsius thermal frame 256x192 (already rotated/mirrored like the display, see [orient])
     * @return best distance in metres (may be +Inf) and its score
     */
    /** Range used by continuous tracking: closer than 0.3 m or beyond 5 m were almost always false locks. */
    val TRACK_CANDIDATES: FloatArray = CANDIDATES.filter { it in 0.3f..5f }.toFloatArray()

    /**
     * Best distance plus the score of [current], so callers can apply hysteresis.
     * Returns (bestZ, bestScore, currentScore).
     */
    fun bestWithCurrent(luma: ByteArray, lw: Int, lh: Int, celsius: FloatArray, tw: Int, th: Int, a: Alignment,
                        current: Float, candidates: FloatArray = TRACK_CANDIDATES): Triple<Float, Float, Float> {
        val tg = gradMag(celsius, tw, th)
        val lg = gradMagLuma(luma, lw, lh)
        var bz = Float.NaN; var bs = -2f
        for (z in candidates) { val s = score(tg, tw, th, lg, lw, lh, a, z); if (s > bs) { bs = s; bz = z } }
        val cs = score(tg, tw, th, lg, lw, lh, a, current)
        return Triple(bz, bs, cs)
    }

    fun bestDistance(luma: ByteArray, lw: Int, lh: Int, celsius: FloatArray, tw: Int, th: Int, a: Alignment): Pair<Float, Float> {
        val tg = gradMag(celsius, tw, th)
        val lg = gradMagLuma(luma, lw, lh)
        var best = Float.NaN to -2f
        for (z in CANDIDATES) {
            val s = score(tg, tw, th, lg, lw, lh, a, z)
            if (s > best.second) best = z to s
        }
        return best
    }

    private fun score(tg: FloatArray, tw: Int, th: Int, lg: FloatArray, lw: Int, lh: Int, a: Alignment, z: Float): Float {
        val m = a.matrix(lw.toFloat(), lh.toFloat(), tw, th, z)
        val p = FloatArray(2)
        var n = 0; var sa = 0.0; var sb = 0.0; var saa = 0.0; var sbb = 0.0; var sab = 0.0
        var y = 2
        while (y < th - 2) {
            var x = 2
            while (x < tw - 2) {
                p[0] = x + 0.5f; p[1] = y + 0.5f
                m.mapPoints(p)
                val lx = p[0].toInt(); val ly = p[1].toInt()
                if (lx in 1 until lw - 1 && ly in 1 until lh - 1) {
                    val va = tg[y * tw + x].toDouble(); val vb = lg[ly * lw + lx].toDouble()
                    sa += va; sb += vb; saa += va * va; sbb += vb * vb; sab += va * vb; n++
                }
                x += 3
            }
            y += 3
        }
        if (n < 200) return -1f
        val cov = sab - sa * sb / n
        val den = sqrt((saa - sa * sa / n) * (sbb - sb * sb / n))
        return if (den <= 1e-9) -1f else (cov / den).toFloat()
    }

    private fun gradMag(c: FloatArray, w: Int, h: Int): FloatArray {
        val g = FloatArray(w * h)
        for (y in 1 until h - 1) for (x in 1 until w - 1) {
            val i = y * w + x
            g[i] = abs(c[i + 1] - c[i - 1]) + abs(c[i + w] - c[i - w])
        }
        return g
    }

    private fun gradMagLuma(l: ByteArray, w: Int, h: Int): FloatArray {
        val g = FloatArray(w * h)
        fun v(i: Int) = (l[i].toInt() and 0xFF).toFloat()
        for (y in 1 until h - 1) for (x in 1 until w - 1) {
            val i = y * w + x
            g[i] = abs(v(i + 1) - v(i - 1)) + abs(v(i + w) - v(i - w))
        }
        return g
    }

    /** Apply the alignment's coarse rotation/mirror to a W*H frame; returns (data, w, h). */
    fun orient(c: FloatArray, w: Int, h: Int, quarterTurns: Int, mirror: Boolean): Triple<FloatArray, Int, Int> {
        var src = c; var sw = w; var sh = h
        repeat(((quarterTurns % 4) + 4) % 4) {
            val d = FloatArray(sw * sh)
            for (y in 0 until sh) for (x in 0 until sw) d[x * sh + (sh - 1 - y)] = src[y * sw + x]   // 90° clockwise
            src = d; val t = sw; sw = sh; sh = t
        }
        if (mirror) {
            val d = FloatArray(sw * sh)
            for (y in 0 until sh) for (x in 0 until sw) d[y * sw + (sw - 1 - x)] = src[y * sw + x]
            src = d
        }
        return Triple(src, sw, sh)
    }
}
