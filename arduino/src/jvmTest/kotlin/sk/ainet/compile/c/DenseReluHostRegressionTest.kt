package sk.ainet.compile.c

import sk.ainet.context.DirectCpuExecutionContext
import sk.ainet.context.ExecutionContext
import sk.ainet.context.data
import sk.ainet.lang.nn.definition
import sk.ainet.lang.nn.network
import sk.ainet.lang.tensor.relu
import sk.ainet.lang.types.FP32
import java.io.File
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The regression that came with the move out of SKaiNET core (SKaiNET-developers/SKaiNET#1735).
 *
 * Model: FP32 `ReLU(xW + b)` with `W = [[1,2,-3],[4,-5,6]]` and `b = [1,2,3]`, two inputs, three
 * scores. The generated library is compiled with the host C++ compiler and asked for all nine
 * inputs from `{-1,0,1}²`. The JVM CPU backend gives the 27 scores exactly; the generated code
 * does not. Until it does, [CCodegenFacade] refuses to export unless the caller opts in.
 *
 * This test pins the defect. When the exporter is repaired it fails, on purpose: change it to
 * require zero wrong scores, and then the default of `allowUnverified` can be reconsidered.
 */
class DenseReluHostRegressionTest {

    private val inputs: List<FloatArray> =
        listOf(-1f, 0f, 1f).flatMap { a -> listOf(-1f, 0f, 1f).map { b -> floatArrayOf(a, b) } }

    /** `ReLU(xW + b)` by hand. */
    private fun expected(x: FloatArray): FloatArray {
        val w = arrayOf(floatArrayOf(1f, 2f, -3f), floatArrayOf(4f, -5f, 6f))
        val b = floatArrayOf(1f, 2f, 3f)
        return FloatArray(3) { o -> maxOf(0f, x[0] * w[0][o] + x[1] * w[1][o] + b[o]) }
    }

    private fun model(ctx: ExecutionContext) = definition<FP32, Float> {
        network(ctx) {
            input(2, "input")
            dense(3, "scores") {
                // A dense layer stores its weight as (outputs, inputs): the transpose of W.
                weights { fromArray(floatArrayOf(1f, 4f, 2f, -5f, -3f, 6f)) }
                bias { fromArray(floatArrayOf(1f, 2f, 3f)) }
            }
            activation("relu") { tensor -> with(tensor) { relu() } }
        }
    }

    @Test
    fun theJvmCpuBackendGivesAll27Scores() {
        val ctx = DirectCpuExecutionContext()
        val module = model(ctx)
        for (x in inputs) {
            val input = data<FP32, Float>(ctx) { tensor { shape(1, 2) { fromArray(x) } } }
            val out = module.forward(input, ctx).data.copyToFloatArray()
            assertContentEquals(expected(x), out, "JVM CPU for ${x.toList()}")
        }
    }

    @Test
    fun exportIsRefusedUnlessTheCallerOptsIn() {
        val failure = runCatching { export(File("build/host-regression/refused"), allowUnverified = false) }.exceptionOrNull()
        assertTrue(failure is UnverifiedExportException, "expected a refusal, got $failure")
    }

    @Test
    fun theGeneratedCodeStillGivesWrongScoresOnTheHost() {
        val dir = File("build/host-regression/dense-relu").apply { deleteRecursively(); mkdirs() }
        val result = export(dir, allowUnverified = true)
        val src = File(result.libraryPath, "src")
        val header = File(src, "denserelu.h").readText()

        val scores = runOnHost(dir, src)
        val table = StringBuilder("input      expected          generated code\n")
        var wrong = 0
        inputs.forEachIndexed { i, x ->
            val want = expected(x)
            val got = scores[i]
            wrong += want.indices.count { want[it] != got[it] }
            table.append("${x.toList()}  ${want.toList()}  ${got.toList()}\n")
        }
        println(table)
        println("wrong scores: $wrong of 27")

        // Known defects of the code generated from SKaiNET 0.68.0. A repair makes these fail.
        assertTrue(wrong > 0, "All 27 scores are right: the exporter was repaired. Update this test and the guard.\n$table")
        // The model takes 2 inputs and holds 9 parameters, 36 bytes. The generated code turns the
        // transpose of the weight into a layer that reads the *input*, so it reads 6 floats from a
        // caller that owns 2, and the header reports that 6 as the input length.
        val inputSize = Regex("""DENSERELU_INPUT_SIZE (\d+)""").find(header)!!.groupValues[1]
        assertTrue(inputSize != "2", "The header reports the right input length: the exporter was repaired. Update this test.")
        assertEquals(
            "0", Regex("""DENSERELU_TOTAL_WEIGHT_SIZE (\d+)""").find(header)!!.groupValues[1],
            "the header reported 0 parameter bytes for a model with 36",
        )
    }

    private fun export(dir: File, allowUnverified: Boolean): ArduinoLibraryResult =
        CCodegenFacade().exportToArduinoLibrary(
            model = "DenseRelu",
            forwardPass = { recording ->
                val module = model(recording)
                val input = data<FP32, Float>(recording) { tensor { shape(1, 2) { fromArray(floatArrayOf(1f, 0f)) } } }
                module.forward(input, recording)
            },
            outputPath = dir.absolutePath,
            libraryName = "DenseRelu",
            allowUnverified = allowUnverified,
        )

    /** Compiles the generated library with a small driver and returns the three scores per input. */
    private fun runOnHost(dir: File, src: File): List<FloatArray> {
        val compiler = System.getenv("CXX") ?: "c++"
        val driver = File(dir, "driver.cpp")
        driver.writeText(
            """
            #include <stdio.h>
            #include "denserelu.h"
            int main() {
                const float v[3] = {-1.0f, 0.0f, 1.0f};
                for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
                    // 16 floats, not 2: the generated code reads past a 2-float input (part of the defect).
                    float in[16] = {v[a], v[b]};
                    float out[16] = {0};
                    if (denserelu_inference(in, out) != 0) return 2;
                    printf("%.9g %.9g %.9g\n", out[0], out[1], out[2]);
                }
                return 0;
            }
            """.trimIndent(),
        )
        val binary = File(dir, "driver")
        run(dir, compiler, "-std=c++11", "-O0", "-I", src.absolutePath, driver.absolutePath, File(src, "denserelu.cpp").absolutePath, "-o", binary.absolutePath)
        val lines = run(dir, binary.absolutePath).trim().lines()
        assertEquals(9, lines.size, "one line of scores per input")
        return lines.map { line -> line.trim().split(" ").map { it.toFloat() }.toFloatArray() }
    }

    private fun run(dir: File, vararg command: String): String {
        val process = try {
            ProcessBuilder(*command).directory(dir).redirectErrorStream(true).start()
        } catch (e: java.io.IOException) {
            throw AssertionError("This test needs a host C++ compiler (c++, or set CXX): ${e.message}")
        }
        val output = process.inputStream.bufferedReader().readText()
        val exit = process.waitFor()
        assertEquals(0, exit, "${command.first()} failed:\n$output")
        return output
    }
}
