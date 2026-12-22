hw.module.extern @std_float_fma<WIDTH: i32>(
  in %clk: i1 {calyx.clk}, in %reset: i1 {calyx.reset}, in %go: i1 {calyx.go},
  in %in0: !hw.int<#hw.param.decl.ref<"WIDTH">>,
  in %in1: !hw.int<#hw.param.decl.ref<"WIDTH">>,
  in %in2: !hw.int<#hw.param.decl.ref<"WIDTH">>,
  out out: !hw.int<#hw.param.decl.ref<"WIDTH">>, out done: i1 {calyx.done}
) attributes {filename = "@FLOAT@/float_fma.sv"}
hw.module.extern @std_float_cast<IN: i32, OUT: i32>(
  in %clk: i1 {calyx.clk}, in %reset: i1 {calyx.reset}, in %go: i1 {calyx.go},
  in %in: !hw.int<#hw.param.decl.ref<"IN">>,
  out out: !hw.int<#hw.param.decl.ref<"OUT">>, out done: i1 {calyx.done}
) attributes {filename = "@FLOAT@/float_cast.sv"}
