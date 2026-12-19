// SPDX-License-Identifier: GPL-3.0-or-later

#include "isa_compat.h"

#include <asm/sigcontext.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/uio.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <new>

#include "loader.h"
#include "lock.h"
#include "log.h"
#include "memobj.h"
#include "pacga.h"
#include "plain_forms.h"
#include "vm.h"

namespace idroid::isa_compat {
namespace {

bool g_jscvt, g_address_pac, g_generic_pac, g_rcpc, g_sha3;
std::atomic<bool> g_cntpct{false};
bool g_pacga_stubs = true;
std::array<uint64_t, 2> g_generic_key;

fpsimd_context* fp_context(mcontext_t& m) {
  auto* p = m.__reserved;
  auto* end = p + sizeof m.__reserved;
  while (static_cast<size_t>(end - p) >= sizeof(_aarch64_ctx)) {
    auto* header = reinterpret_cast<_aarch64_ctx*>(p);
    if (header->size < sizeof *header || (header->size & 15) || header->size > end - p)
      break;
    if (header->magic == FPSIMD_MAGIC && header->size == sizeof(fpsimd_context))
      return reinterpret_cast<fpsimd_context*>(p);
    p += header->size;
  }
  return nullptr;
}

// FJCVTZS truncates toward zero modulo 2^32. The Z flag records whether the
// signed conversion was exact, with negative zero treated as inexact.
bool jscvt(mcontext_t& m, uint32_t insn) {
  auto* fp = fp_context(m);
  if (!fp || (fp->fpcr & 3)) return false;  // Alternate FP modes (AH/FIZ).
  const uint64_t bits = fp->vregs[(insn >> 5) & 31];
  const unsigned exponent = (bits >> 52) & 0x7ff;
  const uint64_t fraction = bits & ((1ull << 52) - 1);
  const bool negative = bits >> 63;
  constexpr uint32_t kInvalid = 1u, kInexact = 1u << 4, kInputDenormal = 1u << 7;
  uint32_t result = 0, exception = 0;
  bool exact = bits == 0;

  if (exponent == 0x7ff) {
    exception = kInvalid;
  } else if (exponent < 1023) {
    if (exponent || fraction)
      exception = exponent == 0 && (fp->fpcr & (1u << 24)) ? kInputDenormal : kInexact;
  } else {
    const unsigned shift = exponent - 1023;
    const uint64_t significand = (1ull << 52) | fraction;
    uint64_t magnitude = 0;
    bool integral = true;
    if (shift < 52) {
      const unsigned right = 52 - shift;
      magnitude = significand >> right;
      integral = (significand & ((1ull << right) - 1)) == 0;
    } else if (shift < 84) {
      magnitude = significand << (shift - 52);
    }
    result = static_cast<uint32_t>(negative ? 0 - magnitude : magnitude);
    const bool in_range = shift <= 31 && magnitude <= (negative ? 0x80000000ull : 0x7fffffffull);
    exception = !in_range ? kInvalid : !integral ? kInexact : 0;
    exact = exception == 0;
  }
  if (fp->fpcr & (exception << 8)) return false;  // Trapping FP exceptions.
  fp->fpsr |= exception;
  if ((insn & 31) != 31) m.regs[insn & 31] = result;
  m.pstate = (m.pstate & ~0xf0000000ull) | (exact ? 1ull << 30 : 0);
  m.pc += 4;
  return true;
}

// Software PACGA yields a keyed 32-bit code in the upper half of the result
// (kernel/pacga.cpp). Keep the key across guest forks so related processes compute the
// same code; the stubs that replace a trapping PACGA read this same key (patch_pacga).
uint64_t generic_code(uint64_t pointer, uint64_t modifier) {
  return pacga::code(g_generic_key.data(), pointer, modifier);
}

// PACGA Xd, Xn, Xm|SP.
bool generic_pac(mcontext_t& m, unsigned rm, unsigned rn, unsigned rd) {
  if (rd != 31) m.regs[rd] = generic_code(rn == 31 ? 0 : m.regs[rn], rm == 31 ? m.sp : m.regs[rm]);
  m.pc += 4;
  return true;
}

// ---- traps replaced by plain instructions ----
//
// Each instruction the processor lacks costs a signal and its return, some microseconds, every
// time. The shared cache has its plain forms already (tools/fwprep/cache.go); the programs, their
// frameworks and the GPU's Metal bundle have not, and nearly every function of theirs returns with
// one. So the first trap in a page of such an image rewrites the page: only the pages that run are
// copied, and only what the Mach-O header calls instructions is looked at. PACGA and FJCVTZS have no
// plain form and go on being done in software.
plain_forms::CodeRanges g_ranges;
Lock g_ranges_lock;

plain_forms::Lacks lacks() {
  return {g_address_pac, g_rcpc, g_cntpct.load(std::memory_order_relaxed)};
}

// The trap at pc: true when its page has been rewritten and the instruction is to run again.
bool rewrite_page(uint64_t pc) {
  static uint32_t words[vm::kPage / 4];  // (under the lock)
  const auto l = lacks();
  if (!l.address_pac && !l.rcpc && !l.cntpct) return false;
  Hold hold(g_ranges_lock);
  if (!g_ranges.contains(pc)) return false;
  const uint64_t page = vm::round_down(pc), page_end = page + vm::kPage;
  // Runs of sections are written each for itself: what lies between them may not even be mapped.
  bool done = false;
  for (int i = 0; i < g_ranges.count; ++i) {
    const auto& r = g_ranges.ranges[i];
    const uint64_t lo = r.lo > page ? r.lo : page;
    const uint64_t hi = r.hi < page_end ? r.hi : page_end;
    if (lo >= hi) continue;
    const size_t count = (hi - lo) / 4;
    memcpy(words, reinterpret_cast<const void*>(lo), count * 4);
    bool changed = false;
    for (size_t k = 0; k < count; ++k)
      if (const uint32_t p = plain_forms::plain_form(words[k], l)) words[k] = p, changed = true;
    if (!changed) continue;
    if (!vm::write_code(lo, words, count * 4)) continue;
    if (pc >= lo && pc < hi) done = true;
  }
  return done;
}

// The trap at pc was taken before another thread rewrote its page: the word is plain by now.
bool rewritten_meanwhile(uint64_t pc) {
  const auto l = lacks();
  if (!l.address_pac && !l.rcpc && !l.cntpct) return false;
  Hold hold(g_ranges_lock);
  return g_ranges.contains(pc) && plain_forms::is_plain(*reinterpret_cast<const uint32_t*>(pc));
}

// The cache already contains unsigned addresses and ikernel disables guest
// address-authentication keys on hosts that implement them. The shared cache's
// authenticated branches, PAC/AUT, XPACD and most LDRAA are rewritten to plain forms when
// it is prepared, and XPACI and the stubs' BRAA where fwprep ran on a host without PAuth
// (tools/fwprep/cache.go: rewriteCode); what reaches here is the LDRAA whose offset no LDR
// takes, corecrypto, and code outside the cache (dyld, the programs).
bool address_pac(mcontext_t& m, uint32_t insn) {
  const uint32_t op = insn & 0xffffe000u;
  const uint32_t unary = insn & 0xffffffe0u;
  if (op == 0xdac10000u || (op == 0xdac12000u && ((insn >> 5) & 31) == 31) ||
      unary == 0xdac143e0u || unary == 0xdac147e0u) {
    m.pc += 4;  // PAC/AUT, their zero-modifier variants, and XPAC.
    return true;
  }

  const uint32_t branch = insn & 0xffdff800u;
  const bool reg_branch = branch == 0xd71f0800u ||
      (branch == 0xd61f0800u && (insn & 31) == 31);
  const bool ret = insn == 0xd65f0bffu || insn == 0xd65f0fffu;
  if (reg_branch || ret) {
    const unsigned reg = ret ? 30 : (insn >> 5) & 31;
    if (reg == 31) return false;
    const uint64_t target = m.regs[reg];
    if ((target & 3) || !vm::range_in_guest(target, 4)) return false;
    if (!ret && (insn & (1u << 21))) m.regs[30] = m.pc + 4;
    m.pc = target;
    return true;
  }

  if ((insn & 0xff200400u) != 0xf8200400u) return false;  // LDRAA/LDRAB.
  const unsigned rn = (insn >> 5) & 31;
  const unsigned rt = insn & 31;
  const bool write_back = insn & (1u << 11);
  if (write_back && rn == rt && rn != 31) return false;
  if (rn == 31 && (m.sp & 15)) return false;
  const int imm = static_cast<int>((insn >> 12) & 0x1ff) - static_cast<int>((insn >> 13) & 0x200);
  const uint64_t addr = (rn == 31 ? m.sp : m.regs[rn]) + imm * 8;
  uint64_t value;
  if (!vm::range_in_guest(addr, sizeof value)) return false;
  iovec local{&value, sizeof value};
  iovec remote{reinterpret_cast<void*>(addr), sizeof value};
  // A bad guest operand should fail without faulting in the host signal handler.
  const int saved_errno = errno;
  const auto bytes = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
  errno = saved_errno;
  if (bytes != sizeof value) return false;
  if (rt != 31) m.regs[rt] = value;
  if (write_back) {
    if (rn == 31) m.sp = addr;
    else m.regs[rn] = addr;
  }
  m.pc += 4;
  return true;
}

// LDAPR{B,H}: a load-acquire, done as LDAR's stronger one. The shared cache's are LDAR
// already where fwprep ran on a host without RCpc (tools/fwprep/cache.go); this is for the
// rest (corecrypto, dyld, the programs).
bool ldapr(mcontext_t& m, uint32_t insn) {
  const unsigned size = 1u << (insn >> 30);
  const unsigned rn = (insn >> 5) & 31;
  const unsigned rt = insn & 31;
  const uint64_t addr = rn == 31 ? m.sp : m.regs[rn];
  // What the hardware would fault on faults here too: unaligned, or not readable (looked at
  // without touching it, so as not to fault in the signal handler).
  if ((addr & (size - 1)) || !vm::range_in_guest(addr, size)) return false;
  uint64_t probe;
  iovec local{&probe, size};
  iovec remote{reinterpret_cast<void*>(addr), size};
  const int saved_errno = errno;
  const auto bytes = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
  errno = saved_errno;
  if (bytes != static_cast<ssize_t>(size)) return false;
  uint64_t value;
  switch (size) {
    case 1: value = __atomic_load_n(reinterpret_cast<uint8_t*>(addr), __ATOMIC_ACQUIRE); break;
    case 2: value = __atomic_load_n(reinterpret_cast<uint16_t*>(addr), __ATOMIC_ACQUIRE); break;
    case 4: value = __atomic_load_n(reinterpret_cast<uint32_t*>(addr), __ATOMIC_ACQUIRE); break;
    default: value = __atomic_load_n(reinterpret_cast<uint64_t*>(addr), __ATOMIC_ACQUIRE); break;
  }
  if (rt != 31) m.regs[rt] = value;
  m.pc += 4;
  return true;
}

// FEAT_SHA3 (EOR3, BCAX, RAX1, XAR): Apple Silicon arm64e binaries (such as macOS
// Installer Progress and SecurityAgent) emit these without a runtime capability check,
// trapping with SIGILL on ARMv8.2-A CPUs like Cortex-A76/A55.
bool sha3(mcontext_t& m, uint32_t insn) {
  auto* fp = fp_context(m);
  if (!fp) return false;
  const unsigned rd = insn & 31;
  const unsigned rn = (insn >> 5) & 31;
  const unsigned rm = (insn >> 16) & 31;
  if ((insn & 0xffe08000u) == 0xce000000u) {  // EOR3 Vd.16B, Vn.16B, Vm.16B, Va.16B
    const unsigned ra = (insn >> 10) & 31;
    fp->vregs[rd] = fp->vregs[rn] ^ fp->vregs[rm] ^ fp->vregs[ra];
  } else if ((insn & 0xffe08000u) == 0xce200000u) {  // BCAX Vd.16B, Vn.16B, Vm.16B, Va.16B
    const unsigned ra = (insn >> 10) & 31;
    fp->vregs[rd] = fp->vregs[rn] ^ (fp->vregs[rm] & ~fp->vregs[ra]);
  } else if ((insn & 0xffe0fc00u) == 0xce608c00u) {  // RAX1 Vd.2D, Vn.2D, Vm.2D
    uint64_t n[2], b[2], d[2];
    memcpy(n, &fp->vregs[rn], sizeof n);
    memcpy(b, &fp->vregs[rm], sizeof b);
    d[0] = n[0] ^ std::rotl(b[0], 1);
    d[1] = n[1] ^ std::rotl(b[1], 1);
    memcpy(&fp->vregs[rd], d, sizeof d);
  } else if ((insn & 0xffe00000u) == 0xce800000u) {  // XAR Vd.2D, Vn.2D, Vm.2D, #imm6
    const int imm6 = static_cast<int>((insn >> 10) & 63u);
    uint64_t n[2], b[2], d[2];
    memcpy(n, &fp->vregs[rn], sizeof n);
    memcpy(b, &fp->vregs[rm], sizeof b);
    d[0] = std::rotr(n[0] ^ b[0], imm6);
    d[1] = std::rotr(n[1] ^ b[1], imm6);
    memcpy(&fp->vregs[rd], d, sizeof d);
  } else {
    return false;
  }
  m.pc += 4;
  return true;
}

}  // namespace

bool emulates_address_pac() { return g_address_pac; }
bool emulates_generic_pac() { return g_generic_pac; }
const uint64_t* generic_key() { return g_generic_key.data(); }
void set_pacga_stubs(bool on) { g_pacga_stubs = on; }
bool pacga_stubs() { return g_generic_pac && g_pacga_stubs; }

void init() {
  const unsigned long hwcap = getauxval(AT_HWCAP);
  g_jscvt = !(hwcap & HWCAP_JSCVT);
  g_address_pac = !(hwcap & HWCAP_PACA);
  g_generic_pac = !(hwcap & HWCAP_PACG);
  g_rcpc = !(hwcap & HWCAP_LRCPC);
  g_sha3 = !(hwcap & HWCAP_SHA3);
  // (also where the processor has PACGA: the shared cache may ask for it all the same, see emulate())
  if (getrandom(g_generic_key.data(), sizeof g_generic_key, 0) != sizeof g_generic_key)
    fatal("cannot initialize software PACGA key");
  if (g_jscvt || g_address_pac || g_generic_pac || g_rcpc || g_sha3)
    ILOG(kLoad, "software ARM64 instructions:%s%s%s%s%s", g_jscvt ? " JSCVT" : "",
         g_address_pac ? " address PAuth" : "", g_generic_pac ? " PACGA" : "",
         g_rcpc ? " RCpc" : "", g_sha3 ? " SHA3" : "");
}

// The host lets a guest read these counters only where its kernel enables them at EL0 (CNTKCTL_EL1),
// and Android leaves the physical counter off: a guest that times its frames reads CNTPCT_EL0 and
// takes SIGILL. Both counters count the same ticks at the same rate, so the physical one answers
// with the virtual one's reading, and CNTFRQ_EL0 with the host's rate.
static uint64_t host_counter() {
  uint64_t v;
  asm volatile("isb; mrs %0, cntvct_el0" : "=r"(v));
  return v;
}

static uint64_t host_frequency() {
  uint64_t f;
  asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
  return f;
}

void note_image(uint64_t header, uint64_t len) {
  Hold hold(g_ranges_lock);
  g_ranges.forget(header, header + len);
  plain_forms::each_code_section(header, len, [](uint64_t lo, uint64_t hi) { g_ranges.add(lo, hi); });
}

void note_copy(uint64_t src, uint64_t dst, uint64_t len) {
  Hold hold(g_ranges_lock);
  g_ranges.copy(src, dst, len);
}

void forget(uint64_t addr, uint64_t len) {
  Hold hold(g_ranges_lock);
  g_ranges.forget(addr, addr + len);
}

void reset_after_fork() { new (&g_ranges_lock) Lock(); }  // (the lock may be another thread's, not here)

void forget_all() {
  reset_after_fork();
  g_ranges.count = 0;
}

bool emulate(ucontext_t* uc) {
  auto& m = uc->uc_mcontext;
  uint32_t insn;
  memcpy(&insn, reinterpret_cast<void*>(m.pc), sizeof insn);
  // Before the feature flags: a host that has all of JSCVT, PAuth and RCpc still traps these.
  const uint32_t op = insn & 0xffffffe0u;
  if (op == 0xd53be020u) {  // mrs xN, CNTPCT_EL0
    g_cntpct.store(true, std::memory_order_relaxed);
    if (rewrite_page(m.pc)) return true;
  }
  if (op == 0xd53be000u ||  // mrs xN, CNTFRQ_EL0
      op == 0xd53be020u ||  // mrs xN, CNTPCT_EL0
      op == 0xd53be040u) {  // mrs xN, CNTVCT_EL0
    const unsigned rt = insn & 31;
    if (rt != 31) m.regs[rt] = op == 0xd53be000u ? host_frequency() : host_counter();
    m.pc += 4;
    return true;
  }
  // PACGA where fwprep found the host's cores to disagree on it: UDF #(1<<15 | m<<10 | n<<5 | d), in
  // the shared cache alone (tools/fwprep/cache.go: Options.SoftPacga).
  if ((insn & 0xffff8000u) == 0x8000u && m.pc >= vm::kSharedRegionBase && m.pc < vm::kAllocHint)
    return generic_pac(m, (insn >> 10) & 31, (insn >> 5) & 31, insn & 31);
  if (!g_jscvt && !g_address_pac && !g_generic_pac && !g_rcpc && !g_sha3) return false;
  if (plain_forms::plain_form(insn, lacks()) && rewrite_page(m.pc)) return true;
  if (g_jscvt && (insn & 0xfffffc00u) == 0x1e7e0000u)
    return jscvt(m, insn);
  if (g_sha3 && (insn & 0xff000000u) == 0xce000000u)
    return sha3(m, insn);
  if (g_generic_pac && pacga::is_pacga(insn)) {
    const unsigned rd = insn & 31;
    const unsigned rn = (insn >> 5) & 31;
    const unsigned rm = (insn >> 16) & 31;
    if (rd != 31) m.regs[rd] = generic_code(rn == 31 ? 0 : m.regs[rn], rm == 31 ? m.sp : m.regs[rm]);
    // This one is done; the next run at this site takes a stub instead, where it can.
    if (g_pacga_stubs) loader::patch_pacga(m.pc, insn);
    m.pc += 4;
    return true;
  }
  if (g_rcpc && (insn & 0x3ffffc00u) == 0x38bfc000u)
    return ldapr(m, insn);
  if (g_address_pac && address_pac(m, insn)) return true;
  // Another thread may have rewritten a shared-cache PACGA to its stub after this thread trapped.
  if (g_generic_pac && g_pacga_stubs && loader::is_pacga_branch(m.pc, insn)) return true;
  return rewritten_meanwhile(m.pc);
}

namespace {

Lock g_unaligned_lock;

uint64_t size_mask(unsigned size) {
  return size >= 8 ? ~0ULL : ((1ULL << (size * 8)) - 1ULL);
}

int64_t sign_extend(uint64_t val, unsigned size) {
  unsigned bits = size * 8;
  uint64_t sign = 1ULL << (bits - 1);
  return static_cast<int64_t>((val ^ sign) - sign);
}

bool probe_readable(uint64_t addr, unsigned size) {
  if (!vm::range_in_guest(addr, size)) return false;
  uint64_t probe = 0;
  iovec local{&probe, size};
  iovec remote{reinterpret_cast<void*>(addr), size};
  const int saved = errno;
  const ssize_t n = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
  errno = saved;
  return n == static_cast<ssize_t>(size);
}

bool check_writable(uint64_t addr, unsigned size) {
  memobj::Region r{};
  return memobj::region(addr, &r) && r.lo <= addr && r.hi >= addr + size && (r.prot & PROT_WRITE);
}

uint64_t atomic_load_unaligned(uint64_t addr, unsigned size) {
  uint64_t val = 0;
  if (((addr & 15) + size) <= 16) {
    uint64_t base = addr & ~15ULL;
    unsigned off = static_cast<unsigned>(addr & 15);
    uint64_t q[2];
    asm volatile("ldaxp %0, %1, [%2]\n\tclrex" : "=&r"(q[0]), "=&r"(q[1]) : "r"(base) : "memory");
    memcpy(&val, reinterpret_cast<const uint8_t*>(q) + off, size);
  } else {
    Hold hold(g_unaligned_lock);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    memcpy(&val, reinterpret_cast<const void*>(addr), size);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
  }
  return val;
}

template <typename Fn>
void atomic_rmw_unaligned(uint64_t addr, unsigned size, Fn&& fn) {
  if (((addr & 15) + size) <= 16) {
    uint64_t base = addr & ~15ULL;
    unsigned off = static_cast<unsigned>(addr & 15);
    for (;;) {
      uint64_t q[2];
      asm volatile("ldaxp %0, %1, [%2]" : "=&r"(q[0]), "=&r"(q[1]) : "r"(base) : "memory");
      uint64_t old = 0;
      memcpy(&old, reinterpret_cast<const uint8_t*>(q) + off, size);
      uint64_t next = old;
      if (!fn(old, next)) {
        asm volatile("clrex" ::: "memory");
        return;
      }
      memcpy(reinterpret_cast<uint8_t*>(q) + off, &next, size);
      uint32_t status = 1;
      asm volatile("stlxp %w0, %1, %2, [%3]" : "=&r"(status) : "r"(q[0]), "r"(q[1]), "r"(base) : "memory");
      if (status == 0) return;
    }
  } else {
    Hold hold(g_unaligned_lock);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    uint64_t old = 0;
    memcpy(&old, reinterpret_cast<const void*>(addr), size);
    uint64_t next = old;
    if (fn(old, next)) {
      memcpy(reinterpret_cast<void*>(addr), &next, size);
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
  }
}

}  // namespace

bool emulate_unaligned_atomic(ucontext_t* uc) {
  auto& m = uc->uc_mcontext;
  uint32_t insn = 0;
  memcpy(&insn, reinterpret_cast<void*>(m.pc), sizeof insn);

  const unsigned rn = (insn >> 5) & 31;
  const unsigned rt = insn & 31;
  const uint64_t base = (rn == 31) ? m.sp : m.regs[rn];

  // 1. STLR / STLLR / LDAR / LDLAR / LDAPR
  const uint32_t ord_op = insn & 0x3ffffc00u;
  if (ord_op == 0x089ffc00u || ord_op == 0x089f7c00u) {
    const unsigned size = 1u << (insn >> 30);
    if ((base & (size - 1)) == 0 || !probe_readable(base, size) || !check_writable(base, size)) return false;
    const uint64_t val = (rt == 31 ? 0 : m.regs[rt]) & size_mask(size);
    atomic_rmw_unaligned(base, size, [val](uint64_t, uint64_t& next) { next = val; return true; });
    m.pc += 4;
    return true;
  }
  if (ord_op == 0x08dffc00u || ord_op == 0x08df7c00u || ord_op == 0x38bfc000u) {
    const unsigned size = 1u << (insn >> 30);
    if ((base & (size - 1)) == 0 || !probe_readable(base, size)) return false;
    const uint64_t val = atomic_load_unaligned(base, size);
    if (rt != 31) m.regs[rt] = val;
    m.pc += 4;
    return true;
  }

  // 2. Unscaled STLUR / LDAPUR* (FEAT_LRCPC2)
  if ((insn & 0x3f200c00u) == 0x19000000u) {
    const unsigned size_code = insn >> 30;
    const unsigned size = 1u << size_code;
    const unsigned opc = (insn >> 22) & 3;
    const int64_t imm9 = static_cast<int32_t>(insn << 11) >> 23;
    const uint64_t addr = base + imm9;
    if ((addr & (size - 1)) == 0 || !probe_readable(addr, size)) return false;
    if (opc == 0) {
      if (!check_writable(addr, size)) return false;
      const uint64_t val = (rt == 31 ? 0 : m.regs[rt]) & size_mask(size);
      atomic_rmw_unaligned(addr, size, [val](uint64_t, uint64_t& next) { next = val; return true; });
    } else {
      uint64_t val = atomic_load_unaligned(addr, size);
      if (opc == 2 && size_code <= 2) val = static_cast<uint64_t>(sign_extend(val, size));
      else if (opc == 3 && size_code <= 1) val = static_cast<uint32_t>(sign_extend(val, size));
      else if (opc != 1) return false;
      if (rt != 31) m.regs[rt] = val;
    }
    m.pc += 4;
    return true;
  }

  // 3. LSE CAS / CASA / CASL / CASAL / CASB / CASH
  if ((insn & 0x3fa07c00u) == 0x08a07c00u) {
    const unsigned size = 1u << (insn >> 30);
    if ((base & (size - 1)) == 0 || !probe_readable(base, size) || !check_writable(base, size)) return false;
    const unsigned rs = (insn >> 16) & 31;
    const uint64_t mask = size_mask(size);
    const uint64_t expected = (rs == 31 ? 0 : m.regs[rs]) & mask;
    const uint64_t desired = (rt == 31 ? 0 : m.regs[rt]) & mask;
    uint64_t old_val = 0;
    atomic_rmw_unaligned(base, size, [&](uint64_t old, uint64_t& next) {
      old_val = old;
      if (old != expected) return false;
      next = desired;
      return true;
    });
    if (rs != 31) m.regs[rs] = old_val;
    m.pc += 4;
    return true;
  }

  // 4. LSE Atomic memory ops (LDADD, LDCLR, LDEOR, LDSET, LDSMAX, LDSMIN, LDUMAX, LDUMIN, SWP)
  if ((insn & 0x3f200c00u) == 0x38200000u) {
    const unsigned size = 1u << (insn >> 30);
    const unsigned opc = (insn >> 12) & 15;
    if (opc > 8 || (base & (size - 1)) == 0 || !probe_readable(base, size) || !check_writable(base, size)) return false;
    const unsigned rs = (insn >> 16) & 31;
    const uint64_t mask = size_mask(size);
    const uint64_t s = (rs == 31 ? 0 : m.regs[rs]) & mask;
    uint64_t old_val = 0;
    atomic_rmw_unaligned(base, size, [&](uint64_t old, uint64_t& next) {
      old_val = old;
      switch (opc) {
        case 0: next = (old + s) & mask; break;
        case 1: next = old & ~s; break;
        case 2: next = old ^ s; break;
        case 3: next = old | s; break;
        case 4: next = (sign_extend(old, size) > sign_extend(s, size)) ? old : s; break;
        case 5: next = (sign_extend(old, size) < sign_extend(s, size)) ? old : s; break;
        case 6: next = (old > s) ? old : s; break;
        case 7: next = (old < s) ? old : s; break;
        case 8: next = s; break;
        default: return false;
      }
      return true;
    });
    if (rt != 31) m.regs[rt] = old_val;
    m.pc += 4;
    return true;
  }

  return false;
}

}  // namespace idroid::isa_compat
