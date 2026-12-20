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
        // resolves without their Gradle Module Metadata. Use -PuseLocalSkainet=true instead.
        google()
        mavenCentral()
    }
}

// SKaiNET is consumed from Maven Central (version pinned in gradle/libs.versions.toml).
//
// Dev-only opt-in: -PuseLocalSkainet=true substitutes sk.ainet.core:* with a sibling SKaiNET
// source checkout, to test this exporter against unreleased core changes. The mapping is explicit
// because the SKaiNET projects publish under POM_ARTIFACT_ID, which Gradle's automatic composite
// substitution does not match against nested project paths.
if (providers.gradleProperty("useLocalSkainet").orNull == "true") {
    includeBuild("../../SKaiNET") {
        dependencySubstitution {
            substitute(module("sk.ainet.core:skainet-lang-core"))
                .using(project(":skainet-lang:skainet-lang-core"))
            substitute(module("sk.ainet.core:skainet-compile-core"))
                .using(project(":skainet-compile:skainet-compile-core"))
            substitute(module("sk.ainet.core:skainet-compile-dag"))
                .using(project(":skainet-compile:skainet-compile-dag"))
        }
    }
}

rootProject.name = "skainet-minerva"
