// Hand-written check of the IREE toolchain: ReLU(xW + b). Not a SKaiNET export.
module {
  func.func @main(%x: tensor<1x2xf32>) -> tensor<1x3xf32> {
    %w = stablehlo.constant dense<[[1.0,2.0,-3.0],[4.0,-5.0,6.0]]> : tensor<2x3xf32>
    %b = stablehlo.constant dense<[[1.0,2.0,3.0]]> : tensor<1x3xf32>
    %z = stablehlo.constant dense<0.0> : tensor<1x3xf32>
    %m = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<1x2xf32>, tensor<2x3xf32>) -> tensor<1x3xf32>
    %a = stablehlo.add %m, %b : tensor<1x3xf32>
    %r = stablehlo.maximum %a, %z : tensor<1x3xf32>
    return %r : tensor<1x3xf32>
  }
}
