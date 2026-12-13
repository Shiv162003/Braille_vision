package com.braillevision.app.ui

import android.view.View
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.braillevision.app.R
import com.braillevision.app.camera.AnalyzedFrame
import com.braillevision.app.camera.CameraFrameSource
import com.braillevision.app.ui.theme.BrailleColors
import com.braillevision.core.reading.ReadingMode
import kotlinx.coroutines.delay
import java.util.concurrent.Executor

/** The reader screen wired to its [ReaderViewModel]. */
@Composable
fun ReaderRoute(viewModel: ReaderViewModel = viewModel()) {
    val state by viewModel.uiState.collectAsStateWithLifecycle()
    ReaderScreen(
        state = state,
        analysisExecutor = viewModel.analysisExecutor,
        onFrame = viewModel::onFrame,
        onReadPage = viewModel::readPage,
        onRepeat = viewModel::repeatLast,
        onRescan = viewModel::rescan,
        onToggleMode = viewModel::toggleMode,
        onSetTorch = viewModel::setTorch,
    )
}

/**
 * Camera preview with the overlay, a live-region status line, and large buttons.
 *
 * TalkBack order: status, last cell, light, then the four buttons. The camera picture and the overlay
 * are decorative and hidden from TalkBack.
 */
@Composable
fun ReaderScreen(
    state: ReaderUiState,
    analysisExecutor: Executor,
    onFrame: (AnalyzedFrame) -> Unit,
    onReadPage: () -> Unit,
    onRepeat: () -> Unit,
    onRescan: () -> Unit,
    onToggleMode: () -> Unit,
    onSetTorch: (Boolean) -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
            setBackgroundColor(android.graphics.Color.BLACK)
        }
    }
    val cameraSource = remember(lifecycleOwner) {
        CameraFrameSource(context, lifecycleOwner, analysisExecutor, onFrame)
    }

    DisposableEffect(cameraSource, previewView) {
        cameraSource.bind(previewView)
        onDispose { cameraSource.unbind() }
    }

    // The camera binds asynchronously, so look for a flash unit for a few seconds.
    var hasTorch by remember { mutableStateOf(false) }
    LaunchedEffect(cameraSource) {
        repeat(TORCH_POLL_ATTEMPTS) {
            if (cameraSource.hasTorch) {
                hasTorch = true
                return@LaunchedEffect
            }
            delay(TORCH_POLL_INTERVAL_MS)
        }
    }
    LaunchedEffect(cameraSource, state.torchOn, hasTorch) {
        if (hasTorch) cameraSource.setTorch(state.torchOn)
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background)
            .safeDrawingPadding(),
    ) {
        StatusArea(
            state = state,
            hasTorch = hasTorch,
            onSetTorch = onSetTorch,
        )

        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .background(Color.Black),
        ) {
            AndroidView(
                factory = { previewView },
                modifier = Modifier
                    .fillMaxSize()
                    .clearAndSetSemantics { },
            )
            OverlayCanvas(
                cells = state.cells,
                frameWidth = state.frameWidth,
                frameHeight = state.frameHeight,
                fingertip = state.fingertip,
                modifier = Modifier.fillMaxSize(),
            )
            val error = state.modelError
            if (error != null) {
                // Already in the status line (and spoken), so hidden here to avoid reading it twice.
                Text(
                    text = error,
                    color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.titleLarge,
                    textAlign = TextAlign.Center,
                    modifier = Modifier
                        .align(Alignment.Center)
                        .background(Color(0xCC000000))
                        .padding(16.dp)
                        .clearAndSetSemantics { },
                )
            }
            Text(
                text = stringResource(R.string.debug_stats, state.fps, state.detectMs),
                color = BrailleColors.Grey,
                style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier
                    .align(Alignment.BottomStart)
                    .background(Color(0x99000000))
                    .padding(horizontal = 8.dp, vertical = 4.dp)
                    .clearAndSetSemantics { },
            )
        }

        ControlBar(
            mode = state.mode,
            onReadPage = onReadPage,
            onRepeat = onRepeat,
            onRescan = onRescan,
            onToggleMode = onToggleMode,
        )
    }
}

@Composable
private fun StatusArea(
    state: ReaderUiState,
    hasTorch: Boolean,
    onSetTorch: (Boolean) -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 8.dp),
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 64.dp),
            contentAlignment = Alignment.CenterStart,
        ) {
            Text(
                text = state.status,
                color = if (state.modelError != null) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onBackground,
                style = MaterialTheme.typography.titleLarge,
                modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
            )
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            val lastCellLabel = stringResource(R.string.last_cell_label)
            val meaning = state.lastMeaning ?: stringResource(R.string.last_cell_none)
            Text(
                text = "$lastCellLabel: $meaning",
                color = MaterialTheme.colorScheme.primary,
                style = MaterialTheme.typography.headlineMedium,
                modifier = Modifier.weight(1f),
            )
            if (hasTorch) {
                val label = stringResource(if (state.torchOn) R.string.button_light_on else R.string.button_light_off)
                val description = stringResource(
                    if (state.torchOn) R.string.button_light_on_description else R.string.button_light_off_description,
                )
                OutlinedButton(
                    onClick = { onSetTorch(!state.torchOn) },
                    modifier = Modifier
                        .heightIn(min = 56.dp)
                        .semantics { contentDescription = description },
                ) {
                    Text(
                        text = label,
                        color = MaterialTheme.colorScheme.onBackground,
                        style = MaterialTheme.typography.labelLarge,
                        modifier = Modifier.clearAndSetSemantics { },
                    )
                }
            }
        }
    }
}

@Composable
private fun ControlBar(
    mode: ReadingMode,
    onReadPage: () -> Unit,
    onRepeat: () -> Unit,
    onRescan: () -> Unit,
    onToggleMode: () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            BigButton(
                label = stringResource(R.string.button_read_page),
                description = stringResource(R.string.button_read_page_description),
                onClick = onReadPage,
                primary = true,
            )
            BigButton(
                label = stringResource(R.string.button_repeat),
                description = stringResource(R.string.button_repeat_description),
                onClick = onRepeat,
                primary = false,
            )
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            BigButton(
                label = stringResource(R.string.button_rescan),
                description = stringResource(R.string.button_rescan_description),
                onClick = onRescan,
                primary = false,
            )
            val explore = mode == ReadingMode.EXPLORE
            BigButton(
                label = stringResource(if (explore) R.string.button_mode_explore else R.string.button_mode_read),
                description = stringResource(
                    if (explore) R.string.button_mode_explore_description else R.string.button_mode_read_description,
                ),
                onClick = onToggleMode,
                primary = false,
            )
        }
    }
}

/** A large, high-contrast button. TalkBack reads [description]; the short [label] is what is shown. */
@Composable
private fun RowScope.BigButton(
    label: String,
    description: String,
    onClick: () -> Unit,
    primary: Boolean,
) {
    val colors = if (primary) {
        ButtonDefaults.buttonColors(
            containerColor = BrailleColors.Yellow,
            contentColor = BrailleColors.Black,
        )
    } else {
        ButtonDefaults.buttonColors(
            containerColor = BrailleColors.White,
            contentColor = BrailleColors.Black,
        )
    }
    Button(
        onClick = onClick,
        colors = colors,
        modifier = Modifier
            .weight(1f)
            .heightIn(min = 72.dp)
            .semantics { contentDescription = description },
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.titleMedium,
            textAlign = TextAlign.Center,
            modifier = Modifier.clearAndSetSemantics { },
        )
    }
}

private const val TORCH_POLL_ATTEMPTS = 20
private const val TORCH_POLL_INTERVAL_MS = 250L
