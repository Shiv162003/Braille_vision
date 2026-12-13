pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "BrailleVision"

// Pure Kotlin logic (vision, layout, language, reading). It is its own build so it
// compiles and tests without the Android SDK; Gradle substitutes it for the
// com.braillevision:core dependency of :app.
includeBuild("core")

include(":app")
