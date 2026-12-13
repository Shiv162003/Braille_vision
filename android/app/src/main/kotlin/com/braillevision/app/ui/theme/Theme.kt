package com.braillevision.app.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

/** Colours used by the app. Yellow on black is the highest-contrast pair for most low-vision users. */
object BrailleColors {
    val Black = Color(0xFF000000)
    val NearBlack = Color(0xFF121212)
    val White = Color(0xFFFFFFFF)
    val Yellow = Color(0xFFFFD600)
    val Cyan = Color(0xFF00E5FF)
    val Magenta = Color(0xFFFF40FF)
    val Red = Color(0xFFFF5252)
    val Grey = Color(0xFFBDBDBD)
}

private val HighContrastDark = darkColorScheme(
    primary = BrailleColors.Yellow,
    onPrimary = BrailleColors.Black,
    primaryContainer = BrailleColors.Yellow,
    onPrimaryContainer = BrailleColors.Black,
    secondary = BrailleColors.Cyan,
    onSecondary = BrailleColors.Black,
    secondaryContainer = BrailleColors.White,
    onSecondaryContainer = BrailleColors.Black,
    tertiary = BrailleColors.Magenta,
    onTertiary = BrailleColors.Black,
    background = BrailleColors.Black,
    onBackground = BrailleColors.White,
    surface = BrailleColors.Black,
    onSurface = BrailleColors.White,
    surfaceVariant = BrailleColors.NearBlack,
    onSurfaceVariant = BrailleColors.White,
    error = BrailleColors.Red,
    onError = BrailleColors.Black,
    outline = BrailleColors.White,
)

private val LargeTypography: Typography = Typography().let { base ->
    base.copy(
        displaySmall = base.displaySmall.copy(fontSize = 40.sp, lineHeight = 48.sp, fontWeight = FontWeight.Bold),
        headlineMedium = base.headlineMedium.copy(fontSize = 30.sp, lineHeight = 38.sp, fontWeight = FontWeight.Bold),
        headlineSmall = base.headlineSmall.copy(fontSize = 26.sp, lineHeight = 34.sp, fontWeight = FontWeight.Bold),
        titleLarge = base.titleLarge.copy(fontSize = 24.sp, lineHeight = 32.sp, fontWeight = FontWeight.Bold),
        titleMedium = base.titleMedium.copy(fontSize = 22.sp, lineHeight = 28.sp, fontWeight = FontWeight.Bold),
        bodyLarge = base.bodyLarge.copy(fontSize = 22.sp, lineHeight = 30.sp),
        bodyMedium = base.bodyMedium.copy(fontSize = 20.sp, lineHeight = 28.sp),
        labelLarge = base.labelLarge.copy(fontSize = 20.sp, lineHeight = 24.sp, fontWeight = FontWeight.Bold),
    )
}

/** Dark, high-contrast Material 3 theme with large type. */
@Composable
fun BrailleVisionTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = HighContrastDark,
        typography = LargeTypography,
        content = content,
    )
}
