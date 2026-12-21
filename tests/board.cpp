#include "Vypcb.h"
#include "Vypcb___024root.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string_view>

static void check(bool passed, const char *why) {
  if (!passed)
    throw std::runtime_error(why);
}

struct Board {
  Vypcb top;
  FILE *scores = fopen("scores.txt", "w");
  std::array<unsigned char, 64> codes{};
  unsigned layer = 0, rows = 0, cycles = 0;
  bool prevGo = false, prevScale = false, prevScore = false;

  void tick() {
    top.clk = 1;
    top.eval();
    top.clk = 0;
    top.eval();
    ++cycles;
    auto &m = *top.rootp;
    bool go = m.ypcb__DOT__model__DOT__go;
    if (go && !prevGo)
      check(!m.ypcb__DOT__model__DOT__mem_0_done,
            "stale host write acknowledgement");
    prevGo = go;
    if (m.ypcb__DOT__model__DOT__mem_32_write_en)
      codes[m.ypcb__DOT__model__DOT__mem_32_addr0] =
          m.ypcb__DOT__model__DOT__mem_32_write_data;
    bool scale = m.ypcb__DOT__model__DOT__mem_33_write_en;
    if (scale && !prevScale && ++layer == 8) {
      fprintf(scores, "%08x ", m.ypcb__DOT__model__DOT__mem_33_write_data);
      for (auto i = codes.rbegin(); i != codes.rend(); ++i)
        fprintf(scores, "%02x", *i);
      fprintf(scores, "\n");
    }
    prevScale = scale;
    bool score = m.ypcb__DOT__model__DOT__mem_90_write_en;
    if (score && !prevScore) {
      check(layer == 8, "projection before all layers finished");
      fprintf(scores, "%08x\n", m.ypcb__DOT__model__DOT__mem_90_write_data);
      ++rows;
    }
    prevScore = score;
  }

  // Model the USER1 data register. Some adapters gate the final DRCK edge.
  uint32_t scan(uint32_t command, int bits = 32) {
    auto pulse = [&]() {
      top.drck = 1;
      tick();
      top.drck = 0;
      tick();
    };
    top.capture = 1;
    pulse();
    top.capture = 0;
    top.shift = 1;
    uint32_t reply = 0;
    for (int i = 0; i < bits; ++i) {
      top.tdi = (command >> i) & 1;
      reply |= uint32_t(top.tdo) << i;
      pulse();
    }
    top.shift = 0;
    top.update = 1;
    tick();
    top.update = 0;
    for (int i = 0; i < 8; ++i)
      tick();
    return reply;
  }

  void run(bool window) {
    check(scores, "cannot create score trace");
    top.sel = 1;
    top.locked = 0;
    top.shift = top.capture = top.drck = top.update = top.tdi = 0;
    for (int i = 0; i < 5; ++i)
      tick();
    top.locked = 1;
    for (int i = 0; i < 5; ++i)
      tick();
    scan(0x30000 | 50257);
    check(scan(0) == 0xa1400000, "accepted an invalid token");
    constexpr unsigned expected[] = {2402, 257, 640, 11};
    unsigned token = 7454;
    for (int step = 0; step < (window ? 33 : 4); ++step) {
      int pos = step % 32;
      if (step == 32) {
        scan(0x10000 | token);
        check((scan(0) & 0xffff0000) == 0xa1600000, "context overflow");
        token = 7454;
      }
      layer = rows = cycles = 0;
      scan((pos ? 0x10000 : 0x30000) | token, step ? 32 : 31);
      check((scan(0x30001) >> 22) == 0x286,
            "expected busy"); // ignored while busy
      while ((top.led & 2) && cycles < 100000000)
        tick();
      scan(0);
      unsigned status = scan(0);
      check((status >> 16) == 0xa100u + pos + 1, "wrong status or length");
      unsigned next = status & 65535;
      check(layer == 8 && rows == 50257 && next < 50257,
            "incomplete prediction");
      printf(
          "Position %d, input %u, prediction %u, %u cycles including scans\n",
          pos, token, next, cycles);
      fflush(stdout);
      fprintf(scores, "%u\n", next);
      fflush(scores);
      if (pos < 4)
        check(next == expected[pos], "unexpected continuation");
      token = next;
    }
    fclose(scores);
    top.final();
  }
};

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  Board board;
  board.run(argc > 1 && std::string_view(argv[1]) == "window");
}
