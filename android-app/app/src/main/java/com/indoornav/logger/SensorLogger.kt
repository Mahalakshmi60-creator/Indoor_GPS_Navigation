package com.indoornav.logger

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Build
import org.json.JSONObject
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import kotlin.math.max

data class SensorAvailability(
    val accelerometer: Boolean,
    val gyroscope: Boolean,
    val magnetometer: Boolean,
    val barometer: Boolean,
)

data class SessionExportInfo(
    val sessionId: String,
    val directory: File,
    val csvFile: File,
    val metaFile: File,
    val sampleCounts: Map<String, Long>,
)

/**
 * Local-only Android sensor recorder using monotonic SensorEvent timestamps (ns).
 * Writes raw sensors.csv + metadata.json compatible with indoor_nav.cli preprocess.
 */
class SensorLogger(
    private val context: Context,
    private val onPdrSample: (sensorType: String, timestampNs: Long, x: Float, y: Float, z: Float, accuracy: Int) -> Unit,
) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val accel = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val gyro = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val mag = sensorManager.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD)
    private val baro = sensorManager.getDefaultSensor(Sensor.TYPE_PRESSURE)

    val availability = SensorAvailability(
        accelerometer = accel != null,
        gyroscope = gyro != null,
        magnetometer = mag != null,
        barometer = baro != null,
    )

    private var writer: BufferedWriter? = null
    private var currentDir: File? = null
    private var currentCsv: File? = null
    private var currentMeta: File? = null
    private var currentSessionId: String = ""
    private var placementLabel: String = "hand"
    private var targetRateHz: Int = 50
    private var recording = false
    private var paused = false

    val sampleCounts = mutableMapOf(
        "accelerometer" to 0L,
        "gyroscope" to 0L,
        "magnetometer" to 0L,
        "barometer" to 0L,
    )
    private val firstTsNs = mutableMapOf<String, Long>()
    private val lastTsNs = mutableMapOf<String, Long>()
    val deviceAlias: String = "android_${Build.MODEL.replace(Regex("[^A-Za-z0-9]"), "_").lowercase(Locale.US)}"

    fun estimatedRateHz(type: String): Double {
        val count = sampleCounts[type] ?: 0L
        val t0 = firstTsNs[type] ?: return 0.0
        val t1 = lastTsNs[type] ?: return 0.0
        val durS = (t1 - t0) * 1e-9
        return if (count > 1 && durS > 0.05) (count - 1) / durS else 0.0
    }

    fun startSession(placement: String, targetHz: Int): String {
        stopAndSave()
        placementLabel = placement
        targetRateHz = max(10, targetHz)
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        currentSessionId = "session_${stamp}_${UUID.randomUUID().toString().take(4)}"
        val root = File(context.filesDir, "sessions/$currentSessionId").apply { mkdirs() }
        currentDir = root
        currentCsv = File(root, "sensors.csv")
        currentMeta = File(root, "metadata.json")
        sampleCounts.keys.forEach { sampleCounts[it] = 0L }
        firstTsNs.clear()
        lastTsNs.clear()

        writer = BufferedWriter(FileWriter(currentCsv!!)).apply {
            write("timestamp_ns,sensor_type,x,y,z,accuracy,device_id_alias,session_id,sampling_rate_estimate_hz\n")
        }
        val periodUs = (1_000_000 / targetRateHz).coerceAtLeast(5_000)
        listOfNotNull(accel, gyro, mag, baro).forEach { s ->
            sensorManager.registerListener(this, s, periodUs)
        }
        recording = true
        paused = false
        return currentSessionId
    }

    fun setPaused(pause: Boolean) {
        paused = pause
    }

    fun stopAndSave(): SessionExportInfo? {
        if (!recording && currentCsv == null) return null
        sensorManager.unregisterListener(this)
        recording = false
        paused = false
        try {
            writer?.flush()
            writer?.close()
        } catch (_: Exception) {
        }
        writer = null

        val dir = currentDir ?: return null
        val csv = currentCsv ?: return null
        val meta = currentMeta ?: return null
        val json = JSONObject().apply {
            put("session_id", currentSessionId)
            put("user_split_id", "local_user")
            put("placement", placementLabel)
            put("building_id", "campus_local")
            put("floor_id", 0)
            put("device_id_alias", deviceAlias)
            put("target_rate_hz", targetRateHz)
            put("has_barometer", availability.barometer)
            put("is_synthetic_demo", false)
            put("mode", "raw_pdr_only_no_ml_model_installed")
            val rates = JSONObject()
            sampleCounts.keys.forEach { rates.put(it, estimatedRateHz(it)) }
            put("estimated_rates_hz", rates)
        }
        meta.writeText(json.toString(2))
        return SessionExportInfo(currentSessionId, dir, csv, meta, sampleCounts.toMap())
    }

    fun deleteAllLocalSessions() {
        stopAndSave()
        File(context.filesDir, "sessions").deleteRecursively()
        currentDir = null
        currentCsv = null
        currentMeta = null
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (!recording || paused) return
        val type = when (event.sensor.type) {
            Sensor.TYPE_ACCELEROMETER -> "accelerometer"
            Sensor.TYPE_GYROSCOPE -> "gyroscope"
            Sensor.TYPE_MAGNETIC_FIELD -> "magnetometer"
            Sensor.TYPE_PRESSURE -> "barometer"
            else -> return
        }
        val ts = event.timestamp
        val x = event.values.getOrElse(0) { Float.NaN }
        val y = if (type == "barometer") Float.NaN else event.values.getOrElse(1) { Float.NaN }
        val z = if (type == "barometer") Float.NaN else event.values.getOrElse(2) { Float.NaN }
        val acc = event.accuracy

        sampleCounts[type] = (sampleCounts[type] ?: 0L) + 1L
        if (!firstTsNs.containsKey(type)) firstTsNs[type] = ts
        lastTsNs[type] = ts

        val rate = estimatedRateHz(type)
        try {
            writer?.write("$ts,$type,$x,$y,$z,$acc,$deviceAlias,$currentSessionId,${"%.2f".format(Locale.US, rate)}\n")
        } catch (_: Exception) {
        }
        onPdrSample(type, ts, x, y, z, acc)
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
