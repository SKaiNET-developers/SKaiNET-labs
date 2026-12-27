pluginManagement {
    repositories {
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        // No mavenLocal() and no composite build: E0 measures what the published artifacts can do.
        google()
        mavenCentral()
    }
}

rootProject.name = "fitq-eval"
