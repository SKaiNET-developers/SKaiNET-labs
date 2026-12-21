import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.kotlin.multiplatform)
}

group = "sk.ainet.labs"

kotlin {
    explicitApi()

    // JVM only for now. The android, apple and linux source sets of the module came along with
    // its history and stay in src/, but no target compiles them here.
    jvm {
        compilerOptions {
            jvmTarget.set(JvmTarget.JVM_21)
        }
    }

    sourceSets {
        commonMain.dependencies {
            implementation(project.dependencies.platform(libs.skainet.bom))
            implementation(libs.skainet.lang.core)
            implementation(libs.skainet.compile.core)
            implementation(libs.skainet.compile.dag)
        }

        commonTest.dependencies {
            implementation(kotlin("test"))
        }

        jvmTest.dependencies {
            // DSL example models and the CPU backend, for the export tests.
            implementation(libs.skainet.lang.models)
            implementation(libs.skainet.backend.cpu)
        }
    }
}

tasks.withType<Test>().configureEach {
    jvmArgs("--add-modules", "jdk.incubator.vector")
    // The template property tests build large strings; 8 GB is what core ran them with.
    maxHeapSize = "8g"
}

// The host regression by itself, with its table: export ReLU(xW + b), compile the generated
// library with the host C++ compiler, print expected and generated scores.
tasks.register<Test>("denseReluHostSample") {
    group = "verification"
    description = "Exports a dense + ReLU model, compiles it on the host and prints the scores."
    val jvmTest = tasks.named<Test>("jvmTest").get()
    testClassesDirs = jvmTest.testClassesDirs
    classpath = jvmTest.classpath
    filter { includeTestsMatching("sk.ainet.compile.c.DenseReluHostRegressionTest") }
    testLogging { showStandardStreams = true }
    outputs.upToDateWhen { false }
}
