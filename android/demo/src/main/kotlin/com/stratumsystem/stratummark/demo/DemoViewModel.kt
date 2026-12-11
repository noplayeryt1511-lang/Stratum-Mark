package com.stratumsystem.stratummark.demo

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.stratumsystem.stratummark.DetectionResult
import com.stratumsystem.stratummark.GenerationOptions
import com.stratumsystem.stratummark.KeyInfo
import com.stratumsystem.stratummark.StratumMark
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

data class UiState(
    val device: String = "",
    val modelName: String? = null,
    val busy: String? = null,
    val keys: List<KeyInfo> = emptyList(),
    val selectedKey: String? = null,
    val watermark: Boolean = true,
    val prompt: String = "Explain how a refrigerator works to a ten-year-old.",
    val output: String = "",
    val genInfo: String = "",
    val detectInput: String = "",
    val detection: DetectionResult? = null,
    val error: String? = null,
)

class DemoViewModel(app: Application) : AndroidViewModel(app) {
    private val sm = StratumMark(app)
    val state = MutableStateFlow(UiState())

    init {
        val d = sm.deviceInfo
        state.update {
            it.copy(
                device = "${d.optString("soc")} · ${d.optInt("n_cores")} cores (${d.optInt("big_cores")}/" +
                    "${d.optInt("mid_cores")}/${d.optInt("little_cores")}) · i8mm=${d.optBoolean("i8mm")} · " +
                    "threads=${d.optInt("default_threads")}",
            )
        }
        refreshKeys()
        // models pushed with adb: adb push model.gguf /sdcard/Android/data/<pkg>/files/
        app.getExternalFilesDir(null)?.listFiles { f -> f.name.endsWith(".gguf") }?.firstOrNull()?.let { load(it) }
    }

    private fun refreshKeys() = state.update { s ->
        val keys = sm.keys.list()
        s.copy(keys = keys, selectedKey = s.selectedKey?.takeIf { id -> keys.any { it.keyId == id } } ?: keys.firstOrNull()?.keyId)
    }

    private fun run(label: String, block: suspend () -> Unit) = viewModelScope.launch {
        state.update { it.copy(busy = label, error = null) }
        try {
            block()
        } catch (e: Exception) {
            state.update { it.copy(error = e.message ?: e.toString()) }
        } finally {
            state.update { it.copy(busy = null) }
        }
    }

    fun load(file: File) = run("Loading ${file.name}") {
        sm.loadModel(file.absolutePath)
        state.update { it.copy(modelName = file.name) }
    }

    fun importModel(uri: Uri) = run("Copying model") {
        val app = getApplication<Application>()
        val name = uri.lastPathSegment?.substringAfterLast('/')?.takeIf { it.endsWith(".gguf") } ?: "model.gguf"
        val dst = File(app.getExternalFilesDir(null), name)
        withContext(Dispatchers.IO) {
            app.contentResolver.openInputStream(uri)!!.use { i -> dst.outputStream().use { o -> i.copyTo(o, 1 shl 20) } }
        }
        sm.loadModel(dst.absolutePath)
        state.update { it.copy(modelName = dst.name) }
    }

    fun newKey() = run("Creating key") {
        withContext(Dispatchers.IO) { sm.keys.generate() }
        refreshKeys()
    }

    fun importKey(json: String) = run("Importing key") {
        val info = withContext(Dispatchers.IO) { sm.keys.import(json) }
        refreshKeys()
        state.update { it.copy(selectedKey = info.keyId) }
    }

    fun selectKey(id: String) = state.update { it.copy(selectedKey = id) }
    fun setWatermark(on: Boolean) = state.update { it.copy(watermark = on) }
    fun setPrompt(p: String) = state.update { it.copy(prompt = p) }
    fun setDetectInput(t: String) = state.update { it.copy(detectInput = t, detection = null) }

    fun generate() = run("Generating") {
        val s = state.value
        val key = if (s.watermark) s.selectedKey ?: error("create or import a key first") else null
        state.update { it.copy(output = "", genInfo = "", detection = null) }
        sm.generateStream(s.prompt, key, GenerationOptions(maxTokens = 256)).collect { piece ->
            state.update { it.copy(output = it.output + piece) }
        }
        val st = sm.lastStats()
        val n = st.getInt("n_gen")
        state.update {
            it.copy(
                genInfo = "$n tokens · ${"%.1f".format(1000.0 * n / st.getDouble("gen_ms"))} tok/s · " +
                    "sampling ${"%.2f".format(st.getDouble("sample_ms") / maxOf(1, n))} ms/token · " +
                    if (key != null) "watermarked ($key)" else "not watermarked",
                detectInput = it.output,
            )
        }
    }

    fun detect() = run("Detecting") {
        val r = sm.detect(state.value.detectInput)
        state.update { it.copy(detection = r) }
    }

    override fun onCleared() {
        sm.close()
    }
}
