import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import java.net.URI

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "com.braillevision.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.braillevision.app"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0-poc"
    }

    buildTypes {
        // Debug is signed with the default debug keystore. No minification in this proof of concept.
        debug {
            isMinifyEnabled = false
        }
        release {
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
    }

    // Model files must stay uncompressed so TFLite and MediaPipe can memory-map them.
    androidResources {
        noCompress += listOf("tflite", "task")
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    implementation(libs.braillevision.core)

    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.lifecycle.runtime.compose)

    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.material3)
    debugImplementation(libs.androidx.compose.ui.tooling)

    implementation(libs.androidx.camera.core)
    implementation(libs.androidx.camera.camera2)
    implementation(libs.androidx.camera.lifecycle)
    implementation(libs.androidx.camera.view)

    implementation(libs.mediapipe.tasks.vision)
    implementation(libs.tensorflow.lite)
    implementation(libs.kotlinx.coroutines.android)

    testImplementation(libs.junit)
}

// The MediaPipe hand landmark model (Apache-2.0, Google) is not kept in git.
// It is downloaded into the assets folder the first time the app is built.
val handModelUrl = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
val handModelFile: File = layout.projectDirectory.file("src/main/assets/hand_landmarker.task").asFile

val downloadHandModel = tasks.register("downloadHandModel") {
    group = "braille vision"
    description = "Downloads the MediaPipe hand landmark model into src/main/assets if it is missing."
    val url = handModelUrl
    val target = handModelFile
    doLast {
        if (target.exists() && target.length() > 0L) {
            return@doLast
        }
        target.parentFile.mkdirs()
        val partial = File(target.parentFile, target.name + ".part")
        try {
            val connection = URI(url).toURL().openConnection()
            connection.connectTimeout = 30_000
            connection.readTimeout = 60_000
            connection.getInputStream().use { input ->
                partial.outputStream().use { output -> input.copyTo(output) }
            }
            if (!partial.renameTo(target)) {
                partial.copyTo(target, overwrite = true)
                partial.delete()
            }
            logger.lifecycle("Downloaded hand_landmarker.task (${target.length()} bytes)")
        } catch (e: Exception) {
            partial.delete()
            logger.warn(
                "WARNING: could not download hand_landmarker.task (${e.message}). " +
                    "The app will build, but finger tracking stays off until the file is in app/src/main/assets."
            )
        }
    }
}

tasks.named("preBuild") {
    dependsOn(downloadHandModel)
}
