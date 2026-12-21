pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        // No mavenLocal(): ~/.m2 can hold POM-only copies of multiplatform libs, which Gradle then
        // resolves without their Gradle Module Metadata.
        google()
        mavenCentral()
    }
}

// SKaiNET is consumed from Maven Central (version pinned in gradle/libs.versions.toml).
rootProject.name = "skainet-arduino"
