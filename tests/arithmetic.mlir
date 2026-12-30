// Exercise shared floating-point units, memory handshakes and loop-carried
// values through the same Calyx emitter used by the board.
func.func @main(%data: memref<4xf32>) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  %three = arith.constant 3 : index
  %x = memref.load %data[%zero] : memref<4xf32>
  %y = memref.load %data[%one] : memref<4xf32>
  %z = memref.load %data[%two] : memref<4xf32>
  %minus = arith.constant -1.0 : f32
  %fma = math.fma %x, %y, %minus : f32
  memref.store %fma, %data[%zero] : memref<4xf32>
  %root = math.sqrt %z : f32
  %q = arith.divf %minus, %root : f32
  memref.store %q, %data[%one] : memref<4xf32>
  %sum:2 = scf.while (%i = %zero, %a = %q) : (index, f32) -> (index, f32) {
    %lt = arith.cmpi slt, %i, %three : index
    scf.condition(%lt) %i, %a : index, f32
  } do {
  ^bb0(%i: index, %a: f32):
    %next = arith.addi %i, %one : index
    %v = arith.addf %a, %minus : f32
    scf.yield %next, %v : index, f32
  }
  memref.store %sum#1, %data[%two] : memref<4xf32>
  %int = arith.fptosi %sum#1 : f32 to i8
  %float = arith.sitofp %int : i8 to f32
  %index = arith.index_cast %int : i8 to index
  %expected = arith.constant -3 : index
  %exact = arith.cmpi eq, %index, %expected : index
  // The token scan replaces a winner only on a strict improvement.
  %best = arith.constant -3.0 : f32
  %tie_wins = arith.cmpf ogt, %float, %best : f32
  %first = arith.select %tie_wins, %z, %float : f32
  %better = arith.cmpf ogt, %q, %minus : f32
  %winner = arith.select %better, %first, %z : f32
  %checked = arith.select %exact, %winner, %z : f32
  memref.store %checked, %data[%three] : memref<4xf32>
  return
}
