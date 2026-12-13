package com.stratumsystem.stratummark.demo

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.stratumsystem.stratummark.GumbelParams
import com.stratumsystem.stratummark.KgwParams
import com.stratumsystem.stratummark.Verdict

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = if (isSystemInDarkTheme()) darkColorScheme() else lightColorScheme()) {
                Surface(Modifier.fillMaxSize()) { DemoScreen() }
            }
        }
    }
}

@Composable
private fun Section(title: String, content: @Composable () -> Unit) {
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(title, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
            content()
        }
    }
}

@Composable
fun DemoScreen(vm: DemoViewModel = viewModel()) {
    val s by vm.state.collectAsState()
    val clipboard = LocalClipboardManager.current
    val pickModel = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri?.let(vm::importModel)
    }
    Column(
        Modifier.safeDrawingPadding().imePadding().verticalScroll(rememberScrollState()).padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text("Stratum Mark", style = MaterialTheme.typography.headlineSmall)
        Text(s.device, style = MaterialTheme.typography.bodySmall)
        if (s.busy != null) {
            Text(s.busy!!, style = MaterialTheme.typography.bodySmall)
            LinearProgressIndicator(Modifier.fillMaxWidth())
        }
        s.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }

        Section("Model") {
            Text(s.modelName ?: "No model loaded", style = MaterialTheme.typography.bodyMedium)
            OutlinedButton(onClick = { pickModel.launch(arrayOf("*/*")) }, enabled = s.busy == null) { Text("Open GGUF…") }
        }

        Section("Watermark key") {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = vm::newKey, enabled = s.busy == null) { Text("New key") }
                OutlinedButton(onClick = { clipboard.getText()?.text?.let(vm::importKey) }, enabled = s.busy == null) {
                    Text("Import from clipboard")
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                s.keys.forEach { k ->
                    FilterChip(selected = k.keyId == s.selectedKey, onClick = { vm.selectKey(k.keyId) },
                        label = { Text(k.keyId.take(16)) })
                }
            }
            s.keys.firstOrNull { it.keyId == s.selectedKey }?.let {
                val pr = it.params
                val desc = when (pr) {
                    is GumbelParams -> "α=${pr.alpha} h=${pr.h}"
                    is KgwParams -> "γ=${pr.gamma} δ=${pr.delta} h=${pr.h}"
                }
                Text("${it.scheme} v${it.version} · $desc · fp ${it.fingerprint}",
                    style = MaterialTheme.typography.bodySmall)
            }
        }

        Section("Generate") {
            OutlinedTextField(s.prompt, vm::setPrompt, Modifier.fillMaxWidth(), label = { Text("Prompt") })
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(checked = s.watermark, onCheckedChange = vm::setWatermark)
                Spacer(Modifier.padding(4.dp))
                Text(if (s.watermark) "Watermark on" else "Watermark off")
            }
            Button(onClick = vm::generate, enabled = s.busy == null && s.modelName != null) { Text("Generate") }
            if (s.output.isNotEmpty()) Text(s.output, style = MaterialTheme.typography.bodyMedium)
            if (s.genInfo.isNotEmpty()) Text(s.genInfo, style = MaterialTheme.typography.bodySmall)
        }

        Section("Detect") {
            OutlinedTextField(s.detectInput, vm::setDetectInput, Modifier.fillMaxWidth().heightIn(min = 96.dp),
                label = { Text("Text to check") })
            Button(onClick = vm::detect, enabled = s.busy == null && s.modelName != null && s.keys.isNotEmpty()) { Text("Detect") }
            s.detection?.let { r ->
                val label = when (r.verdict) {
                    Verdict.WATERMARKED -> "✓ Watermarked"
                    Verdict.NOT_WATERMARKED -> "✗ Not watermarked"
                    Verdict.INSUFFICIENT -> "? Not conclusive"
                }
                Text(label, style = MaterialTheme.typography.titleMedium)
                Text(r.message, style = MaterialTheme.typography.bodySmall)
                Text("z = ${"%.2f".format(r.zScore)} (threshold ${r.zThreshold}) · p = ${"%.2e".format(r.pValue)} · " +
                    (if (r.scheme == "kgw") "${r.nGreen}/${r.nScored} green · " else "${r.nScored} scored · ") + "FPR ≤ ${"%.1e".format(r.falsePositiveRate)}",
                    style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}
