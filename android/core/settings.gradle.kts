// The core module is its own Gradle build so it compiles and tests on any
// machine with a JDK, without the Android SDK. The app build includes it.
pluginManagement {
    repositories {
        gradlePluginPortal()
        mavenCentral()
    }
}
dependencyResolutionManagement {
    repositories { mavenCentral() }
}
rootProject.name = "core"
