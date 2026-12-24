#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/recompiler/ir/passes/ResourceTracking.h"
#include "graphics/shader/recompiler/ir/passes/ShaderInfoCollection.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;
namespace IR         = Recompiler::IR;
namespace Decoder    = Recompiler::Decoder;
namespace CFG        = Recompiler::CFG;

constexpr const char* Name         = "kyty_shim_srt_walker_page_cache";
constexpr uint32_t    HostSubgroup = 32u;
constexpr size_t      PageBytes    = 4096u;
constexpr size_t      PageCount    = 6u;

int g_failures = 0;

void Check(bool ok, const std::string& what) {
	if (ok) return;
	if (g_failures++ < 16) {
		std::fprintf(stderr, "%s: FAILED: %s\n", Name, what.c_str());
	}
}

struct GuestMap {
	struct Entry {
		IR::SrtWalkerPage kind    = IR::SrtWalkerPage::Direct;
		const uint8_t*    backing = nullptr;
	};
	std::unordered_map<uint64_t, Entry> pages;
	uint64_t                            dirty_line_mask = 0;
	uint32_t                            page_calls      = 0;
	uint32_t                            read_line_calls = 0;
};

GuestMap g_guest_map;

IR::SrtWalkerPage TestPage(uint64_t address, bool, const uint8_t*& backing) {
	++g_guest_map.page_calls;
	const uint64_t page = address & ~(uint64_t {PageBytes} - 1u);
	const auto     it   = g_guest_map.pages.find(page);
	if (it == g_guest_map.pages.end()) {
		backing = nullptr;
		return IR::SrtWalkerPage::Direct;
	}
	backing = it->second.backing;
	return it->second.kind;
}

bool TestRead(uint64_t, uint32_t&, bool, const uint8_t*) {
	return false;
}

bool TestReadLine(uint64_t address, uint32_t& value, bool, const uint8_t* backing, bool& line_clean) {
	++g_guest_map.read_line_calls;
	if (backing == nullptr) {
		line_clean = false;
		return false;
	}
	const uint64_t offset = address & (uint64_t {PageBytes} - 1u);
	const uint64_t bit    = uint64_t {1} << (offset >> 6u);
	line_clean            = (g_guest_map.dirty_line_mask & bit) == 0u;
	std::memcpy(&value, backing + offset, sizeof(value));
	return true;
}

struct PageArena {
	explicit PageArena(size_t pages) : m_bytes(pages * PageBytes + PageBytes, 0u) {
		const auto raw     = reinterpret_cast<uintptr_t>(m_bytes.data());
		const auto aligned = (raw + PageBytes - 1u) & ~(uintptr_t {PageBytes} - 1u);
		m_base             = reinterpret_cast<uint8_t*>(aligned);
	}

	uint8_t* PagePtr(size_t index) {
		return m_base + index * PageBytes;
	}

	void WriteU32(size_t page_index, size_t byte_offset, uint32_t value) {
		std::memcpy(PagePtr(page_index) + byte_offset, &value, sizeof(value));
	}

private:
	std::vector<uint8_t> m_bytes;
	uint8_t*             m_base = nullptr;
};

struct IrFixture {
	IR::Program      program;
	Decoder::Program decoded;
	CFG::Graph       cfg;

	explicit IrFixture(uint32_t user_data_count = 8u) {
		program.stage           = ShaderType::Compute;
		program.wave_size       = 64u;
		program.user_data_base  = 0u;
		program.user_data_count = user_data_count;
		program.block_storage.push_back(std::make_unique<IR::Block>());
		auto* entry            = program.block_storage.back().get();
		entry->id              = 0u;
		entry->terminator.kind = CFG::TerminatorKind::Return;
		program.blocks.push_back(entry);

		CFG::BasicBlock basic;
		cfg.blocks.push_back(basic);
		cfg.entry_block = 0u;
	}

	IR::Value Emit(IR::ValueOpcode op, std::initializer_list<IR::Value> args = {}, uint64_t flags = 0u) {
		return IR::Value(&program.blocks[0]->AppendNewInst(op, args, flags));
	}

	IR::Value UserData(uint32_t reg) {
		return Emit(IR::ValueOpcode::GetUserData, {IR::Value(static_cast<IR::ScalarReg>(reg))});
	}

	IR::Value Buffer(std::array<IR::Value, 4> dwords) {
		return Emit(IR::ValueOpcode::GetBufferResource, {dwords[0], dwords[1], dwords[2], dwords[3]});
	}

	uint64_t AddMemory(IR::MemoryInfo info, uint32_t pc) {
		const uint32_t index = static_cast<uint32_t>(program.memory_info.size());
		program.memory_info.push_back(info);
		return std::bit_cast<uint64_t>(IR::MemoryFlags {.index = index, .pc = pc});
	}

	IR::Value LoadAddr(IR::Value lo, IR::Value hi, uint32_t offset, uint32_t pc) {
		const auto handle = Emit(IR::ValueOpcode::GetAddressResource, {lo, hi});
		return Emit(IR::ValueOpcode::LoadAddressU32, {handle, IR::Value(offset), IR::Value(0u), IR::Value(true)},
		            AddMemory({.kind = IR::ResourceKind::ScalarAddress, .offset = 0u, .data_dwords = 1u, .data_bits = 32u}, pc));
	}

	void Track() {
		ShaderComputeInputInfo compute {};
		compute.threads_num[0]     = 64u;
		compute.threads_num[1]     = 1u;
		compute.threads_num[2]     = 1u;
		compute.wave_size          = 64u;
		compute.host_subgroup_size = HostSubgroup;
		IR::TrackResources(program, decoded, cfg, {.compute = &compute});
		IR::CollectShaderInfo(program, {.compute = &compute});
	}
};

IR::ResourcePlan BuildEvictionPlan() {
	IrFixture f(8u);
	const auto s0 = f.UserData(0);
	const auto s1 = f.UserData(1);

	const auto p1_lo        = f.LoadAddr(s0, s1, 0u, 0x10u);
	const auto p0_before    = f.LoadAddr(s0, s1, 16u, 0x20u);
	const auto p2_lo        = f.LoadAddr(p1_lo, s1, 0u, 0x30u);
	const auto p3_lo        = f.LoadAddr(p2_lo, s1, 0u, 0x40u);
	const auto p4_lo        = f.LoadAddr(p3_lo, s1, 0u, 0x50u);
	const auto p5_lo        = f.LoadAddr(p4_lo, s1, 0u, 0x60u);
	const auto p5_val0      = f.LoadAddr(p5_lo, s1, 8u, 0x70u);
	const auto p5_val1      = f.LoadAddr(p5_lo, s1, 12u, 0x80u);
	const auto p0_after     = f.LoadAddr(s0, s1, 32u, 0x90u);

	const auto x0      = f.Emit(IR::ValueOpcode::BitwiseXor32, {p0_before, p5_val0});
	const auto x1      = f.Emit(IR::ValueOpcode::BitwiseXor32, {p5_val1, p0_after});
	const auto combined = f.Emit(IR::ValueOpcode::BitwiseXor32, {x0, x1});
	const auto records = f.Emit(IR::ValueOpcode::ReadFirstLane, {combined, IR::Value(true)});
	const auto target  = f.Buffer({f.UserData(4), f.UserData(5), records, IR::Value(0x16204u)});
	const auto lane    = f.Emit(IR::ValueOpcode::LaneId);
	f.Emit(IR::ValueOpcode::StoreBufferU32,
	       {target, lane, IR::Value(0u), IR::Value(0u), IR::Value(7u), IR::Value(true)},
	       f.AddMemory({.kind = IR::ResourceKind::Buffer, .offset = 0u, .data_dwords = 1u, .data_bits = 32u, .idxen = true},
	                   0xa0u));
	f.Track();
	return IR::ExtractResourcePlan(f.program);
}

void RunBackingEvictionAndSwapTest(const IR::ResourcePlan& plan) {
	PageArena backing_a(PageCount + 1u);
	const uintptr_t common_hi = 0x12u;
	const uint64_t  guest_base = (uint64_t {common_hi} << 32u) | 0x10000000ull;

	for (size_t i = 0; i < PageCount; ++i) {
		const uint64_t page_addr = guest_base + i * PageBytes;
		g_guest_map.pages[page_addr] = {IR::SrtWalkerPage::Backing, backing_a.PagePtr(i)};
		if (i + 1u < PageCount) {
			backing_a.WriteU32(i, 0u, static_cast<uint32_t>(page_addr + PageBytes));
		}
		backing_a.WriteU32(i, 16u, 0x1000u + static_cast<uint32_t>(i));
		backing_a.WriteU32(i, 32u, 0x2000u + static_cast<uint32_t>(i));
	}
	backing_a.WriteU32(5u, 8u, 0x00abcdefu);
	backing_a.WriteU32(5u, 12u, 0x01020304u);

	const std::array<uint32_t, 8> ud {
	    static_cast<uint32_t>(guest_base), static_cast<uint32_t>(common_hi), 0u, 0u,
	    0x200000u, 4u << 16u, 1u, 0u};
	IR::SrtRuntime            runtime {.user_data = ud};
	IR::ResourceSnapshot      snapshot;
	IR::ResourceSpecialization specialization;
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "MaterializeResources failed for 6-page backing chain");
	const uint32_t expected1 = 0x1000u ^ 0x00abcdefu ^ 0x01020304u ^ 0x2000u;
	Check(snapshot.buffers.size() == 1u && snapshot.buffers[0].dwords[2] == expected1,
	      "6-page backing chain mismatch after cache eviction");

	backing_a.WriteU32(PageCount, 0u, static_cast<uint32_t>(guest_base + PageBytes));
	backing_a.WriteU32(PageCount, 16u, 0x3333u);
	backing_a.WriteU32(PageCount, 32u, 0x4444u);
	g_guest_map.pages[guest_base].backing = backing_a.PagePtr(PageCount);

	snapshot       = {};
	specialization = {};
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "MaterializeResources failed after backing page swap");
	const uint32_t expected2 = 0x3333u ^ 0x00abcdefu ^ 0x01020304u ^ 0x4444u;
	Check(snapshot.buffers.size() == 1u && snapshot.buffers[0].dwords[2] == expected2,
	      "swapped backing page used stale cached backing pointer across walks");
	g_guest_map.pages.clear();
}

void RunDirectHostPagesTest(const IR::ResourcePlan& plan) {
	PageArena direct_arena(PageCount);
	const auto base_ptr = reinterpret_cast<uintptr_t>(direct_arena.PagePtr(0));
	const uint32_t common_hi = static_cast<uint32_t>(base_ptr >> 32u);
	for (size_t i = 0; i < PageCount; ++i) {
		const uint64_t page_addr = reinterpret_cast<uintptr_t>(direct_arena.PagePtr(i));
		if ((page_addr >> 32u) != common_hi) {
			g_guest_map.pages.clear();
			return;
		}
		g_guest_map.pages[page_addr] = {IR::SrtWalkerPage::Direct, nullptr};
		if (i + 1u < PageCount) {
			direct_arena.WriteU32(i, 0u, static_cast<uint32_t>(page_addr + PageBytes));
		}
		direct_arena.WriteU32(i, 16u, 0x5100u + static_cast<uint32_t>(i));
		direct_arena.WriteU32(i, 32u, 0x6200u + static_cast<uint32_t>(i));
	}
	direct_arena.WriteU32(5u, 8u, 0x11223344u);
	direct_arena.WriteU32(5u, 12u, 0x01010101u);

	const std::array<uint32_t, 8> ud {
	    static_cast<uint32_t>(base_ptr), common_hi, 0u, 0u,
	    0x200000u, 4u << 16u, 1u, 0u};
	IR::SrtRuntime            runtime {.user_data = ud};
	IR::ResourceSnapshot      snapshot;
	IR::ResourceSpecialization specialization;
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "MaterializeResources failed for Direct 6-page chain");
	const uint32_t expected1 = 0x5100u ^ 0x11223344u ^ 0x01010101u ^ 0x6200u;
	Check(snapshot.buffers.size() == 1u && snapshot.buffers[0].dwords[2] == expected1,
	      "Direct 6-page chain mismatch after cache eviction");

	direct_arena.WriteU32(5u, 12u, 0x02020202u);
	direct_arena.WriteU32(0u, 32u, 0x7777u);
	snapshot       = {};
	specialization = {};
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "MaterializeResources failed on mutated Direct pages");
	const uint32_t expected2 = 0x5100u ^ 0x11223344u ^ 0x02020202u ^ 0x7777u;
	Check(snapshot.buffers.size() == 1u && snapshot.buffers[0].dwords[2] == expected2,
	      "Direct page cache hit or eviction returned stale value after host mutation");
	g_guest_map.pages.clear();
}

void RunPerLoadLineCacheTest(const IR::ResourcePlan& plan) {
	PageArena arena(PageCount);
	const uintptr_t common_hi  = 0x13u;
	const uint64_t  guest_base = (uint64_t {common_hi} << 32u) | 0x20000000ull;

	for (size_t i = 0; i < PageCount; ++i) {
		const uint64_t page_addr = guest_base + i * PageBytes;
		g_guest_map.pages[page_addr] = {IR::SrtWalkerPage::PerLoad, arena.PagePtr(i)};
		if (i + 1u < PageCount) {
			arena.WriteU32(i, 0u, static_cast<uint32_t>(page_addr + PageBytes));
		}
		arena.WriteU32(i, 16u, 0x2100u + static_cast<uint32_t>(i));
		arena.WriteU32(i, 32u, 0x3200u + static_cast<uint32_t>(i));
	}
	arena.WriteU32(5u, 8u, 0x12345678u);
	arena.WriteU32(5u, 12u, 0x87654321u);

	const std::array<uint32_t, 8> ud {
	    static_cast<uint32_t>(guest_base), static_cast<uint32_t>(common_hi), 0u, 0u,
	    0x200000u, 4u << 16u, 1u, 0u};
	IR::SrtRuntime            runtime {.user_data = ud};
	IR::ResourceSnapshot      snapshot;
	IR::ResourceSpecialization specialization;

	g_guest_map.dirty_line_mask = 0u;
	g_guest_map.read_line_calls = 0u;
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "MaterializeResources failed for PerLoad clean-line cache test");
	const uint32_t expected1 = 0x2100u ^ 0x12345678u ^ 0x87654321u ^ 0x3200u;
	Check(snapshot.buffers.size() == 1u && snapshot.buffers[0].dwords[2] == expected1,
	      "PerLoad clean-line cache mismatch");
	const uint32_t clean_calls = g_guest_map.read_line_calls;
	Check(clean_calls == PageCount,
	      "PerLoad clean-line cache did not coalesce same-line loads to one call per page");

	g_guest_map.dirty_line_mask = 1u;
	g_guest_map.read_line_calls = 0u;
	arena.WriteU32(5u, 8u, 0x11112222u);
	snapshot       = {};
	specialization = {};
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "MaterializeResources failed for PerLoad dirty-line test");
	const uint32_t expected2 = 0x2100u ^ 0x11112222u ^ 0x87654321u ^ 0x3200u;
	Check(snapshot.buffers.size() == 1u && snapshot.buffers[0].dwords[2] == expected2,
	      "PerLoad dirty-line test returned stale data");
	Check(g_guest_map.read_line_calls > clean_calls,
	      "PerLoad dirty line was erroneously cached across loads");

	g_guest_map.dirty_line_mask = 0u;
	g_guest_map.pages.clear();
}

void RunStridedPowerOfTwoAliasingTest(const IR::ResourcePlan& plan) {
	constexpr uint64_t StrideBytes = 32u * PageBytes;
	PageArena          arena(PageCount);
	const uintptr_t    common_hi  = 0x14u;
	const uint64_t     guest_base = (uint64_t {common_hi} << 32u) | 0x30000000ull;

	for (size_t i = 0; i < PageCount; ++i) {
		const uint64_t page_addr = guest_base + i * StrideBytes;
		g_guest_map.pages[page_addr] = {IR::SrtWalkerPage::Backing, arena.PagePtr(i)};
		if (i + 1u < PageCount) {
			arena.WriteU32(i, 0u, static_cast<uint32_t>(page_addr + StrideBytes));
		}
		arena.WriteU32(i, 16u, 0x4100u + static_cast<uint32_t>(i));
		arena.WriteU32(i, 32u, 0x5200u + static_cast<uint32_t>(i));
	}
	arena.WriteU32(5u, 8u, 0x13579bdfu);
	arena.WriteU32(5u, 12u, 0x2468ace0u);

	const std::array<uint32_t, 8> ud {
	    static_cast<uint32_t>(guest_base), static_cast<uint32_t>(common_hi), 0u, 0u,
	    0x200000u, 4u << 16u, 1u, 0u};
	IR::SrtRuntime            runtime {.user_data = ud};
	IR::ResourceSnapshot      snapshot;
	IR::ResourceSpecialization specialization;

	g_guest_map.page_calls = 0u;
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "MaterializeResources failed for 128 KiB strided Backing test");
	const uint32_t expected = 0x4100u ^ 0x13579bdfu ^ 0x2468ace0u ^ 0x5200u;
	Check(snapshot.buffers.size() == 1u && snapshot.buffers[0].dwords[2] == expected,
	      "128 KiB strided Backing chain mismatch");
	Check(g_guest_map.page_calls == PageCount,
	      "128 KiB strided Backing chain suffered page-cache aliasing eviction");

	for (size_t i = 0; i < PageCount; ++i) {
		g_guest_map.pages[guest_base + i * StrideBytes].kind = IR::SrtWalkerPage::PerLoad;
	}
	g_guest_map.dirty_line_mask = 0u;
	g_guest_map.page_calls      = 0u;
	g_guest_map.read_line_calls = 0u;
	snapshot                    = {};
	specialization              = {};
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "MaterializeResources failed for 128 KiB strided PerLoad test");
	Check(snapshot.buffers.size() == 1u && snapshot.buffers[0].dwords[2] == expected,
	      "128 KiB strided PerLoad chain mismatch");
	Check(g_guest_map.page_calls == PageCount,
	      "128 KiB strided PerLoad chain evicted page_answers entries");
	Check(g_guest_map.read_line_calls == PageCount,
	      "128 KiB strided PerLoad chain evicted clean_lines cache entries");

	g_guest_map.pages.clear();
}

}

int main() {
	IR::SetSrtWalkerGuestMemory({.page = TestPage, .read = TestRead, .read_line = TestReadLine});
	const auto plan = BuildEvictionPlan();
	Check(plan.info.buffers.size() == 1u && plan.info.buffers[0].written,
	      "eviction plan did not track target buffer");
	if (g_failures == 0) {
		RunBackingEvictionAndSwapTest(plan);
		RunDirectHostPagesTest(plan);
		RunPerLoadLineCacheTest(plan);
		RunStridedPowerOfTwoAliasingTest(plan);
	}
	if (g_failures != 0) {
		return 1;
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
