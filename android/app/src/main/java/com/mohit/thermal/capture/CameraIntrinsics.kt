package com.mohit.thermal.capture

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import org.json.JSONArray
import org.json.JSONObject

/**
 * Factory calibration the phone reports for its main back camera (Camera2), if any:
 * intrinsics [fx, fy, cx, cy, s] in pixels of the active array, radial/tangential distortion, lens pose.
 * Many phones report nothing or zeros, so callers must check [valid].
 */
object CameraIntrinsics {
    data class Info(val cameraId: String, val intrinsics: FloatArray?, val distortion: FloatArray?, val poseT: FloatArray?,
                    val poseR: FloatArray?, val activeW: Int, val activeH: Int, val focalMm: Float?) {
        val valid get() = intrinsics != null && intrinsics[0] > 1f
        fun toJson() = JSONObject().apply {
            put("camera_id", cameraId); put("active_array", JSONArray(listOf(activeW, activeH)))
            intrinsics?.let { put("intrinsics_fx_fy_cx_cy_s", JSONArray(it.toList())) }
            distortion?.let { put("distortion", JSONArray(it.toList())) }
            poseT?.let { put("pose_translation_m", JSONArray(it.toList())) }
            poseR?.let { put("pose_rotation_quat", JSONArray(it.toList())) }
            focalMm?.let { put("focal_mm", it) }
        }
    }

    fun read(ctx: Context): Info? = runCatching {
        val cm = ctx.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val id = cm.cameraIdList.firstOrNull { cm.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK }
            ?: return null
        val c = cm.getCameraCharacteristics(id)
        val arr = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        Info(id, c.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION), c.get(CameraCharacteristics.LENS_DISTORTION),
            c.get(CameraCharacteristics.LENS_POSE_TRANSLATION), c.get(CameraCharacteristics.LENS_POSE_ROTATION),
            arr?.width() ?: 0, arr?.height() ?: 0, c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull())
    }.getOrNull()
}
