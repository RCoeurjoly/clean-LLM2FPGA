#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/Plugins/PassPlugin.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include <cmath>

using namespace mlir;
using namespace mlir::arith;

namespace {
LogicalResult expandFloor(math::FloorOp op, PatternRewriter &b) {
  auto x = op.getOperand();
  auto negative = NegFOp::create(b, op.getLoc(), x);
  auto ceil = math::CeilOp::create(b, op.getLoc(), negative);
  // floor(x) has the magnitude of ceil(-x) and the sign of x, including -0.
  b.replaceOpWithNewOp<math::CopySignOp>(op, ceil, x);
  return success();
}

Value lowerFloat(Operation *op) {
  ImplicitLocOpBuilder b(op->getLoc(), op);
  auto x = op->getOperand(0);
  auto type = dyn_cast<FloatType>(op->getResult(0).getType());
  if (!type)
    return {};
  auto integer = b.getIntegerType(type.getWidth());
  auto fp = [&](double n) {
    return ConstantOp::create(b, b.getFloatAttr(type, n));
  };
  auto bits = [&](Value v) { return BitcastOp::create(b, integer, v); };
  if (isa<UIToFPOp>(op))
    return x.getType().isInteger(1) ? SelectOp::create(b, x, fp(1), fp(0))
                                    : Value{};
  auto signMask = APInt::getSignMask(type.getWidth());
  auto sign = ConstantIntOp::create(b, integer, signMask);
  if (isa<MinimumFOp, MaximumFOp>(op)) {
    // arith-expand picks the RHS on equality. Override min(-0,+0) and
    // max(+0,-0).
    bool min = isa<MinimumFOp>(op);
    auto y = op->getOperand(1);
    auto zero = ConstantIntOp::create(b, integer, 0);
    auto lhs = CmpIOp::create(b, CmpIPredicate::eq, bits(x), min ? sign : zero);
    auto rhs = CmpIOp::create(b, CmpIPredicate::eq, bits(y), min ? zero : sign);
    auto prefer = AndIOp::create(b, lhs, rhs);
    b.setInsertionPointAfter(op);
    auto result = SelectOp::create(b, prefer, x, op->getResult(0));
    op->getResult(0).replaceAllUsesExcept(result, result);
    return {};
  }
  if (isa<NegFOp>(op))
    return BitcastOp::create(b, type, XOrIOp::create(b, bits(x), sign));

  auto rest = ConstantIntOp::create(b, integer, ~signMask);
  auto raw = bits(x);
  auto low = AndIOp::create(b, raw, rest);
  if (isa<math::CopySignOp>(op)) {
    auto high = AndIOp::create(b, bits(op->getOperand(1)), sign);
    return BitcastOp::create(b, type, OrIOp::create(b, high, low));
  }
  auto magnitude = BitcastOp::create(b, type, low);
  if (isa<math::AbsFOp>(op))
    return magnitude;

  // MLIR's roundeven expansion rounds 0x3effffff to 1. At 2^(precision-1)
  // an ULP is 1, so a single addition rounds directly to an even integer.
  auto magic = fp(std::ldexp(1.0, type.getFPMantissaWidth() - 1));
  auto sum = AddFOp::create(b, magnitude, magic);
  auto rounded = bits(SubFOp::create(b, sum, magic));
  auto high = AndIOp::create(b, raw, sign);
  auto value = BitcastOp::create(b, type, OrIOp::create(b, rounded, high));
  auto small = CmpFOp::create(b, CmpFPredicate::OLT, magnitude, magic);
  return SelectOp::create(b, small, value, x);
}

struct PrepareCalyx : PassWrapper<PrepareCalyx, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrepareCalyx)
  StringRef getArgument() const final { return "prepare-calyx"; }
  StringRef getDescription() const final { return "Prepare MLIR for Calyx"; }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<ArithDialect, math::MathDialect>();
  }
  void runOnOperation() final {
    IRRewriter b(&getContext());
    // The upstream expansion adds +0 to an unadjusted -0. Restore its sign.
    getOperation().walk([&](math::CeilOp op) {
      b.setInsertionPointAfter(op);
      auto ceil = math::CopySignOp::create(b, op.getLoc(), op, op.getOperand());
      b.replaceAllUsesExcept(op, ceil, ceil);
    });
    RewritePatternSet patterns(&getContext());
    populateMathPolynomialApproximationPatterns(patterns, [](StringRef name) {
      return name == "math.exp" || name == "math.tanh";
    });
    math::populateExpansionPatterns(patterns, {"rsqrt", "fpowi", "ceil"});
    patterns.add(expandFloor);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
    getOperation().walk([&](Operation *op) {
      if (isa<NegFOp, math::RoundEvenOp, MinimumFOp, MaximumFOp, UIToFPOp,
              math::CopySignOp, math::AbsFOp>(op)) {
        if (auto result = lowerFloat(op))
          b.replaceOp(op, result);
      }
    });
  }
};
} // namespace

extern "C" PassPluginLibraryInfo mlirGetPassPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "Calyx", "0.1.0",
          [] { PassRegistration<PrepareCalyx>(); }};
}
