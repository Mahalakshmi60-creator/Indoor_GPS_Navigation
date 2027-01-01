package com.indoornav.logger

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import kotlin.math.max

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                IndoorNavApp()
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun IndoorNavApp() {
    val context = LocalContext.current
    val pdrEngine = remember { LivePdrEngine() }
    var pathSnapshot by remember { mutableStateOf(listOf(PathPoint(0f, 0f))) }
    var stepCount by remember { mutableIntStateOf(0) }
    var headingDeg by remember { mutableDoubleStateOf(0.0) }
    var statusText by remember { mutableStateOf("Idle — Raw PDR fallback (no ML model installed)") }
    var isRecording by remember { mutableStateOf(false) }
    var isPaused by remember { mutableStateOf(false) }
    var placement by remember { mutableStateOf("hand") }
    var targetRateHz by remember { mutableIntStateOf(50) }
    var lastExport by remember { mutableStateOf<SessionExportInfo?>(null) }
    var floorPlanUri by remember { mutableStateOf<Uri?>(null) }
    var selectedTab by remember { mutableIntStateOf(0) }

    val logger = remember {
        SensorLogger(context) { type, ts, x, y, z, _ ->
            pdrEngine.onSample(type, ts, x, y, z)
            if (pdrEngine.stepCount != stepCount || type == "gyroscope") {
                stepCount = pdrEngine.stepCount
                headingDeg = pdrEngine.currentHeadingDeg()
                pathSnapshot = pdrEngine.path.toList()
            }
        }
    }

    val imagePicker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        floorPlanUri = uri
    }

    val tabs = listOf("Session", "Sensors", "Live Nav", "Floor Plan", "Summary", "Settings")

    Scaffold(
        topBar = { TopAppBar(title = { Text("IndoorNav Logger (PDR)") }) },
    ) { padding ->
        Column(modifier = Modifier.padding(padding).fillMaxSize()) {
            ScrollableTabRow(selectedTabIndex = selectedTab) {
                tabs.forEachIndexed { idx, label ->
                    Tab(selected = selectedTab == idx, onClick = { selectedTab = idx }, text = { Text(label) })
                }
            }

            Column(
                modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                when (selectedTab) {
                    0 -> {
                        Text("Status: $statusText", style = MaterialTheme.typography.titleMedium)
                        Text("Placement: $placement | Target rate: $targetRateHz Hz")
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            listOf("hand", "pocket", "bag").forEach { p ->
                                FilterChip(
                                    selected = placement == p,
                                    onClick = { placement = p },
                                    label = { Text(p) },
                                )
                            }
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Button(
                                enabled = !isRecording,
                                onClick = {
                                    pdrEngine.reset()
                                    val sid = logger.startSession(placement, targetRateHz)
                                    isRecording = true
                                    isPaused = false
                                    statusText = "Recording $sid (local only)"
                                },
                            ) { Text("Start") }
                            Button(
                                enabled = isRecording,
                                onClick = {
                                    isPaused = !isPaused
                                    logger.setPaused(isPaused)
                                    statusText = if (isPaused) "Paused" else "Recording (local only)"
                                },
                            ) { Text(if (isPaused) "Resume" else "Pause") }
                            Button(
                                enabled = isRecording,
                                onClick = {
                                    lastExport = logger.stopAndSave()
                                    isRecording = false
                                    isPaused = false
                                    statusText = "Saved locally: ${lastExport?.sessionId ?: "none"}"
                                },
                            ) { Text("Stop & Save") }
                        }
                        OutlinedButton(onClick = {
                            pdrEngine.reset()
                            pathSnapshot = listOf(PathPoint(0f, 0f))
                            stepCount = 0
                        }) { Text("Reset Path") }
                        Text(
                            "Privacy: No account, cloud upload, or location permission is used.",
                            style = MaterialTheme.typography.bodySmall,
                        )
                    }

                    1 -> {
                        Text("Hardware Sensor Status", style = MaterialTheme.typography.titleMedium)
                        val av = logger.availability
                        listOf(
                            "accelerometer" to av.accelerometer,
                            "gyroscope" to av.gyroscope,
                            "magnetometer" to av.magnetometer,
                            "barometer" to av.barometer,
                        ).forEach { (name, ok) ->
                            val rate = logger.estimatedRateHz(name)
                            Text("• $name: ${if (ok) "Available" else "UNAVAILABLE"} (${"%.1f".format(rate)} Hz)")
                        }
                    }

                    2 -> {
                        Text("Live Estimated Path (Raw PDR Fallback)", style = MaterialTheme.typography.titleMedium)
                        Text("No learned ML/fusion model is installed. Estimate shown is raw PDR.")
                        Text("Steps: $stepCount | Heading: ${"%.1f".format(headingDeg)}°")
                        LivePathCanvas(pathSnapshot, Modifier.fillMaxWidth().height(320.dp))
                    }

                    3 -> {
                        Text("Floor-Plan Import", style = MaterialTheme.typography.titleMedium)
                        Button(onClick = { imagePicker.launch("image/*") }) { Text("Import Floor-Plan Photo") }
                        if (floorPlanUri != null) {
                            Text("Selected image URI: $floorPlanUri")
                            Text("Process this image offline using: python -m indoor_nav.cli process-floorplan --input <photo>")
                        } else {
                            Text("No floor-plan image imported yet.")
                        }
                    }

                    4 -> {
                        Text("Session Summary", style = MaterialTheme.typography.titleMedium)
                        val exp = lastExport
                        if (exp == null) {
                            Text("No saved session yet. Record and tap Stop & Save on the Session tab.")
                        } else {
                            Text("Session: ${exp.sessionId}")
                            Text("Mode: Raw PDR (no learned model installed)")
                            exp.sampleCounts.forEach { (k, v) -> Text("• $k: $v samples") }
                            Button(onClick = {
                                val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", exp.csvFile)
                                val sendIntent = Intent(Intent.ACTION_SEND).apply {
                                    type = "text/csv"
                                    putExtra(Intent.EXTRA_STREAM, uri)
                                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                                }
                                context.startActivity(Intent.createChooser(sendIntent, "Export sensors.csv"))
                            }) { Text("Share sensors.csv") }
                        }
                        OutlinedButton(onClick = {
                            logger.deleteAllLocalSessions()
                            lastExport = null
                            statusText = "Local session data deleted"
                        }) { Text("Delete All Local Data") }
                    }

                    5 -> {
                        Text("Settings", style = MaterialTheme.typography.titleMedium)
                        Text("Target sampling rate: $targetRateHz Hz")
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            listOf(25, 50, 100).forEach { hz ->
                                FilterChip(selected = targetRateHz == hz, onClick = { targetRateHz = hz }, label = { Text("$hz Hz") })
                            }
                        }
                        Text("Model status: None installed (graceful PDR fallback active).")
                    }
                }
            }
        }
    }
}

@Composable
fun LivePathCanvas(points: List<PathPoint>, modifier: Modifier = Modifier) {
    Canvas(modifier = modifier.background(Color(0xFFF3F5F7))) {
        if (points.isEmpty()) return@Canvas
        val minX = points.minOf { it.x } - 1f
        val maxX = points.maxOf { it.x } + 1f
        val minY = points.minOf { it.y } - 1f
        val maxY = points.maxOf { it.y } + 1f
        val span = max(maxX - minX, maxY - minY).coerceAtLeast(2f)
        val pad = 24f
        val scale = (minOf(size.width, size.height) - 2f * pad) / span

        fun mapPt(p: PathPoint): Offset {
            val sx = pad + (p.x - minX) * scale
            val sy = size.height - (pad + (p.y - minY) * scale)
            return Offset(sx, sy)
        }

        val strokePath = Path()
        points.forEachIndexed { idx, pt ->
            val o = mapPt(pt)
            if (idx == 0) strokePath.moveTo(o.x, o.y) else strokePath.lineTo(o.x, o.y)
        }
        drawPath(strokePath, color = Color(0xFF1565C0), style = Stroke(width = 5f))
        drawCircle(color = Color(0xFF2E7D32), radius = 10f, center = mapPt(points.first()))
        drawCircle(color = Color(0xFFC62828), radius = 10f, center = mapPt(points.last()))
    }
}
