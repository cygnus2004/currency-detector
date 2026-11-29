package com.currency.detector

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.speech.tts.TextToSpeech
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    private lateinit var viewFinder: PreviewView
    private lateinit var tvFps: TextView
    private lateinit var tvDenomination: TextView
    private lateinit var tvGuidance: TextView
    private lateinit var btnFlash: Button
    private lateinit var btnTestMode: Button

    // Benchmark Controls
    private lateinit var layoutBenchmark: LinearLayout
    private lateinit var rgGroundTruth: RadioGroup
    private lateinit var tvBenchmarkLive: TextView
    private lateinit var btnLogCorrect: Button
    private lateinit var btnLogWrong: Button
    private lateinit var tvBenchmarkStats: TextView
    private lateinit var btnExportCsv: Button
    private lateinit var btnClearCsv: Button

    private lateinit var cameraExecutor: ExecutorService
    private var camera: Camera? = null
    private var isTorchOn = false
    private var isTestMode = false

    private var tts: TextToSpeech? = null
    private var isTtsReady = false

    private val stabilizer = CurrencyStabilizer(
        windowSize = 7,
        minHits = 5,
        cooldownMillis = 3500L,
        minSwitchMillis = 1500L
    )
    private var vibrator: Vibrator? = null

    // Live Telemetry for Benchmarking
    private var lastDetectedDenom: String = "none"
    private var lastConfidence: Float = 0.0f
    private var lastLatencyMs: Long = 0L

    // In-memory stats counter
    private var totalTests = 0
    private var correctTests = 0

    companion object {
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
        private const val CSV_FILENAME = "benchmark_log.csv"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        viewFinder = findViewById(R.id.viewFinder)
        tvFps = findViewById(R.id.tvFps)
        tvDenomination = findViewById(R.id.tvDenomination)
        tvGuidance = findViewById(R.id.tvGuidance)
        btnFlash = findViewById(R.id.btnFlash)
        btnTestMode = findViewById(R.id.btnTestMode)

        // Benchmark UI bindings
        layoutBenchmark = findViewById(R.id.layoutBenchmark)
        rgGroundTruth = findViewById(R.id.rgGroundTruth)
        tvBenchmarkLive = findViewById(R.id.tvBenchmarkLive)
        btnLogCorrect = findViewById(R.id.btnLogCorrect)
        btnLogWrong = findViewById(R.id.btnLogWrong)
        tvBenchmarkStats = findViewById(R.id.tvBenchmarkStats)
        btnExportCsv = findViewById(R.id.btnExportCsv)
        btnClearCsv = findViewById(R.id.btnClearCsv)

        vibrator = getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
        cameraExecutor = Executors.newSingleThreadExecutor()

        tts = TextToSpeech(this, this)

        initBenchmarkFileAndStats()

        btnFlash.setOnClickListener {
            toggleTorch()
        }

        btnTestMode.setOnClickListener {
            toggleTestMode()
        }

        btnLogCorrect.setOnClickListener {
            recordBenchmarkSample(isCorrect = true)
        }

        btnLogWrong.setOnClickListener {
            recordBenchmarkSample(isCorrect = false)
        }

        btnExportCsv.setOnClickListener {
            exportCsvFile()
        }

        btnClearCsv.setOnClickListener {
            resetBenchmarkData()
        }

        if (allPermissionsGranted()) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS)
        }
    }

    private fun toggleTestMode() {
        isTestMode = !isTestMode
        if (isTestMode) {
            layoutBenchmark.visibility = View.VISIBLE
            btnTestMode.text = "Test: ON"
            btnTestMode.setBackgroundColor(0xFF388E3C.toInt()) // Green
            Toast.makeText(this, "Benchmarking Mode Active. Select note and test angles.", Toast.LENGTH_SHORT).show()
        } else {
            layoutBenchmark.visibility = View.GONE
            btnTestMode.text = "Test Mode"
            btnTestMode.setBackgroundColor(0xFF424242.toInt())
        }
    }

    private fun getSelectedGroundTruth(): String {
        val checkedId = rgGroundTruth.checkedRadioButtonId
        if (checkedId == -1) return "20"
        val rb = findViewById<RadioButton>(checkedId)
        return rb?.text?.toString()?.replace("₹", "")?.trim() ?: "20"
    }

    private fun getBenchmarkFile(): File {
        return File(getExternalFilesDir(null), CSV_FILENAME)
    }

    private fun initBenchmarkFileAndStats() {
        try {
            val file = getBenchmarkFile()
            if (!file.exists()) {
                FileWriter(file, false).use { writer ->
                    writer.write("timestamp,ground_truth,predicted,confidence,latency_ms,is_correct\n")
                }
                totalTests = 0
                correctTests = 0
            } else {
                // Read existing line count for persistence across app restarts
                var lines = 0
                var correct = 0
                file.forEachLine { line ->
                    if (lines > 0 && line.isNotBlank()) {
                        val parts = line.split(",")
                        if (parts.size >= 6) {
                            if (parts[5].trim().equals("YES", ignoreCase = true)) {
                                correct++
                            }
                        }
                    }
                    lines++
                }
                totalTests = (lines - 1).coerceAtLeast(0)
                correctTests = correct
            }
            updateStatsDisplay()
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }

    private fun recordBenchmarkSample(isCorrect: Boolean) {
        val groundTruth = getSelectedGroundTruth()
        val detected = if (lastDetectedDenom.isNotEmpty()) lastDetectedDenom else "none"
        val conf = lastConfidence
        val latency = lastLatencyMs

        val dateFormat = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
        val timestamp = dateFormat.format(Date())
        val outcome = if (isCorrect) "YES" else "NO"

        try {
            val file = getBenchmarkFile()
            FileWriter(file, true).use { writer ->
                writer.write("$timestamp,$groundTruth,$detected,${String.format(Locale.US, "%.3f", conf)},$latency,$outcome\n")
            }

            totalTests++
            if (isCorrect) correctTests++
            updateStatsDisplay()

            triggerHaptic()
            val msg = if (isCorrect) "Logged: ₹$groundTruth Correct (Conf: ${(conf*100).toInt()}%)"
                      else "Logged Error: Target ₹$groundTruth vs Detected ₹$detected"
            Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
        } catch (e: Exception) {
            Toast.makeText(this, "Failed to log test: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    private fun updateStatsDisplay() {
        val pct = if (totalTests > 0) (correctTests * 100) / totalTests else 0
        tvBenchmarkStats.text = "Tests: $totalTests | Score: $correctTests/$totalTests ($pct%)"
    }

    private fun resetBenchmarkData() {
        try {
            val file = getBenchmarkFile()
            FileWriter(file, false).use { writer ->
                writer.write("timestamp,ground_truth,predicted,confidence,latency_ms,is_correct\n")
            }
            totalTests = 0
            correctTests = 0
            updateStatsDisplay()
            Toast.makeText(this, "Benchmark logs cleared.", Toast.LENGTH_SHORT).show()
        } catch (e: Exception) {
            Toast.makeText(this, "Error clearing logs: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    private fun exportCsvFile() {
        val file = getBenchmarkFile()
        if (!file.exists() || totalTests == 0) {
            Toast.makeText(this, "No test data recorded yet. Log tests first!", Toast.LENGTH_SHORT).show()
            return
        }

        try {
            val uri = FileProvider.getUriForFile(
                this,
                "${applicationContext.packageName}.fileprovider",
                file
            )

            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                type = "text/csv"
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_SUBJECT, "Currency Detector Field Benchmark Log")
                putExtra(Intent.EXTRA_TEXT, "Field evaluation benchmark log from Currency Detector.\nTotal Tests: $totalTests, Score: $correctTests/$totalTests")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }

            startActivity(Intent.createChooser(shareIntent, "Share Benchmark CSV"))
        } catch (e: Exception) {
            Toast.makeText(this, "Export failed: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val result = tts?.setLanguage(Locale("en", "IN"))
            if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                tts?.setLanguage(Locale.US)
            }
            tts?.setSpeechRate(1.0f)
            isTtsReady = true
            speak("Currency assistant ready")
        }
    }

    private fun speak(text: String, interrupt: Boolean = true) {
        if (!isTtsReady) return
        val queueMode = if (interrupt) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        tts?.speak(text, queueMode, null, "UTTERANCE_ID")
    }

    private fun triggerHaptic() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            vibrator?.vibrate(VibrationEffect.createOneShot(80, VibrationEffect.DEFAULT_AMPLITUDE))
        } else {
            @Suppress("DEPRECATION")
            vibrator?.vibrate(80)
        }
    }

    private fun toggleTorch() {
        camera?.let {
            if (it.cameraInfo.hasFlashUnit()) {
                isTorchOn = !isTorchOn
                it.cameraControl.enableTorch(isTorchOn)
                btnFlash.text = if (isTorchOn) "Flash: ON" else "Flash"
            }
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(viewFinder.surfaceProvider)
            }

            val imageAnalyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor, CurrencyAnalyzer(this) { detectedNotes, topConf, fps, latencyMs ->
                        val result = stabilizer.update(detectedNotes)

                        runOnUiThread {
                            tvFps.text = String.format(Locale.US, "FPS: %.1f | Latency: %d ms", fps, latencyMs)

                            lastDetectedDenom = detectedNotes.firstOrNull() ?: "none"
                            lastConfidence = topConf
                            lastLatencyMs = latencyMs

                            if (isTestMode) {
                                val confPct = (topConf * 100).toInt()
                                val target = getSelectedGroundTruth()
                                val matchIndicator = if (lastDetectedDenom == target) "✅ Match" else "⚠️"
                                tvBenchmarkLive.text = "Target: ₹$target | Detected: ₹$lastDetectedDenom ($confPct%) $matchIndicator"
                            }

                            if (result.stableDenom != null) {
                                tvDenomination.text = "₹${result.stableDenom}"
                                tvGuidance.text = result.phrase
                            } else if (result.isConflict) {
                                tvDenomination.text = "Conflict"
                                tvGuidance.text = result.phrase
                            } else {
                                tvDenomination.text = "Searching..."
                                tvGuidance.text = getString(R.string.hold_steady)
                            }

                            if (result.shouldAnnounce && result.phrase.isNotEmpty()) {
                                speak(result.phrase, interrupt = true)
                                triggerHaptic()
                            }
                        }
                    })
                }

            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA

            try {
                cameraProvider.unbindAll()
                camera = cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalyzer)
            } catch (exc: Exception) {
                Toast.makeText(this, "Failed to bind camera use cases: ${exc.message}", Toast.LENGTH_SHORT).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE_PERMISSIONS) {
            if (allPermissionsGranted()) {
                startCamera()
            } else {
                Toast.makeText(this, getString(R.string.camera_permission_needed), Toast.LENGTH_LONG).show()
                finish()
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        tts?.stop()
        tts?.shutdown()
    }
}
