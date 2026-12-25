#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shaderCompiler.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace Libs::Graphics {

struct PipelineCacheTestAccess {
	using Program = PipelineCache::Program;
};

}

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;
namespace IR         = Recompiler::IR;
using Program        = PipelineCacheTestAccess::Program;

constexpr uint32_t ShiftLane       = 0x34020082u;
constexpr uint32_t CallThroughS0   = 0xbe802100u;
constexpr uint32_t ReturnThroughS0 = 0xbe802000u;
constexpr uint32_t WaitAll         = 0xbf8c0000u;
constexpr uint32_t LoadFormatX     = 0xe0001000u;
constexpr uint32_t FromS8          = 0x80020201u;
constexpr uint32_t FromS12         = 0x80030201u;
constexpr uint32_t StoreRaw[]      = {0xe0701000u, 0x80010201u};
constexpr uint32_t EndProgram      = 0xbf810000u;
constexpr uint32_t Format32UInt    = 20;
constexpr uint32_t SwizzleXyzw     = 0xfacu;
constexpr uint32_t Records         = 128u;
constexpr uint64_t FirstLeaf       = 0x200900000ull;
constexpr uint64_t SecondLeaf      = 0x200900100ull;
constexpr uint64_t OutputAddress   = 0x200820000ull;
constexpr uint64_t FirstInput      = 0x200810000ull;
constexpr uint64_t SecondInput     = 0x200830000ull;
constexpr uint32_t Dispatches      = 6u;

const std::vector<uint32_t> Caller {ShiftLane, CallThroughS0, WaitAll, StoreRaw[0], StoreRaw[1], EndProgram};
const std::vector<uint32_t> FirstCode {LoadFormatX, FromS8, ReturnThroughS0};
const std::vector<uint32_t> SecondCode {LoadFormatX, FromS12, ReturnThroughS0};

std::atomic<int> g_failures {0};

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "FAILED: %s\n", what.c_str());
	g_failures.fetch_add(1, std::memory_order_relaxed);
}

using Memory = std::map<uint64_t, std::vector<uint32_t>>;

bool ReadMemory(void* userdata, uint64_t address, std::span<uint32_t> words) {
	const auto& memory = *static_cast<const Memory*>(userdata);
	for (const auto& [base, code]: memory) {
		const uint64_t end = base + code.size() * sizeof(uint32_t);
		if (address < base || address >= end || (address - base) % sizeof(uint32_t) != 0) continue;
		const auto first = (address - base) / sizeof(uint32_t);
		for (size_t i = 0; i < words.size(); i++) {
			words[i] = first + i < code.size() ? code[first + i] : 0u;
		}
		return true;
	}
	return false;
}

using Sharp = std::array<uint32_t, 4>;

constexpr Sharp MakeSharp(uint64_t address) {
	return {static_cast<uint32_t>(address), static_cast<uint32_t>((address >> 32u) & 0xffffu), Records * 4u,
	        SwizzleXyzw | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u)};
}

struct Stage {
	ShaderComputeInputInfo     info {};
	std::vector<uint32_t>      plan_user_data;
	Recompiler::CompileOptions options;

	Stage(): plan_user_data(16, 0u) {
		info.wave_size          = 64;
		info.host_subgroup_size = 64;
		info.threads_num[0]     = 64;
		info.threads_num[1]     = 1;
		info.threads_num[2]     = 1;
		info.thread_ids_num     = 1;
		options.stage              = ShaderType::Compute;
		options.wave_size          = 64;
		options.shader_hash        = 0x11e4ed0u;
		options.dump_ir            = false;
		options.user_data          = plan_user_data;
		options.input_info.compute = &info;
	}
};

std::array<uint32_t, 16> UserData(uint64_t leaf) {
	std::array<uint32_t, 16> user_data {};
	user_data[0] = static_cast<uint32_t>(leaf);
	user_data[1] = static_cast<uint32_t>(leaf >> 32u);
	const auto output = MakeSharp(OutputAddress);
	const auto first  = MakeSharp(FirstInput);
	const auto second = MakeSharp(SecondInput);
	std::ranges::copy(output, user_data.begin() + 4);
	std::ranges::copy(first, user_data.begin() + 8);
	std::ranges::copy(second, user_data.begin() + 12);
	return user_data;
}

Recompiler::ShaderSource Linked(const Stage& stage, const std::vector<uint32_t>& code) {
	auto source = Recompiler::PrepareShaderSource(Caller, stage.options);
	Check(source.calls.size() == 1 && !source.expand_calls && Recompiler::LinkShaderSource(source, code),
	      "the recipe links like the precook links it");
	return source;
}

IR::ResourcePlan Plan(const Stage& stage, const Recompiler::ShaderSource& source) {
	auto translated = Recompiler::TranslateProgram(source.linked->decoded, stage.options);
	translated.program.source_reads = source.reads;
	return IR::ExtractResourcePlan(translated.program);
}

std::vector<std::vector<uint32_t>> Buffers(const IR::ResourceSnapshot& snapshot) {
	std::vector<std::vector<uint32_t>> buffers;
	for (const auto& buffer: snapshot.buffers) buffers.emplace_back(buffer.dwords.begin(), buffer.dwords.end());
	return buffers;
}

std::vector<std::vector<uint32_t>> Fresh(const Stage& stage, const std::vector<uint32_t>& code,
                                         const IR::SrtRuntime& runtime) {
	const auto           plan = Plan(stage, Linked(stage, code));
	IR::ResourceSnapshot snapshot;
	IR::ResourceSpecialization specialization;
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization),
	      "a fresh translation of the linked program materializes");
	return Buffers(snapshot);
}

void Precook(const Stage& stage, Program& program, const std::vector<uint32_t>& code) {
	auto source = Linked(stage, code);
	auto plan   = Plan(stage, source);
	if (program.call_source == nullptr) {
		program.call_source = std::make_unique<Recompiler::ShaderSource>(std::move(source));
		program.UseLinkedPlan(std::move(plan));
	} else {
		program.KeepLinkedPlan(code, std::make_shared<IR::ResourcePlan>(std::move(plan)));
	}
}

struct Run {
	uint32_t translations = 0;
	uint32_t exact        = 0;
	uint32_t watched      = 0;
};

Run Alternate(const Stage& stage, Program& program) {
	Memory memory {{FirstLeaf, FirstCode}, {SecondLeaf, SecondCode}};
	Run    run;
	for (uint32_t dispatch = 0; dispatch < Dispatches; dispatch++) {
		const bool  first     = dispatch % 2u == 0u;
		const auto  user_data = UserData(first ? FirstLeaf : SecondLeaf);
		const auto& code      = first ? FirstCode : SecondCode;
		const IR::SrtRuntime runtime {.user_data                  = user_data,
		                              .userdata                   = &memory,
		                              .read_specialization_memory = ReadMemory,
		                              .source_reads               = &program.call_source->reads};
		auto changed = program.RefreshCallSource(runtime);
		if (changed && program.RestoreLinkedPlan()) changed = false;
		if (changed) {
			run.translations++;
			auto translated = Recompiler::TranslateProgram(program.call_source->linked->decoded, stage.options);
			translated.program.source_reads = program.call_source->reads;
			program.UseLinkedPlan(IR::ExtractResourcePlan(translated.program));
		} else if (!changed) {
			program.PublishAheadCallSnapshot();
		}
		const auto linked = program.FunctionCode();
		Check(std::ranges::equal(linked, code), "the dispatch links the leaf its call target names");
		if (!IR::MaterializeResources(*program.resource_plan, runtime, program.resources, program.specialization)) {
			Check(false, "the dispatch materializes its resources");
			continue;
		}
		run.exact += Buffers(program.resources) == Fresh(stage, code, runtime);
		run.watched += program.ahead_call_snapshot != nullptr &&
		               program.ahead_call_snapshot->source_reads == program.call_source->reads;
	}
	return run;
}

void PrecookedLinkings() {
	Stage   stage;
	Program program;
	Precook(stage, program, FirstCode);
	Precook(stage, program, SecondCode);
	Check(program.linked_plans.size() == 1, "the precook keeps the plan of the second linked code");
	const auto run = Alternate(stage, program);
	Check(run.translations == 0, "a dispatch whose call target alternates between two precooked leaves translated " +
	                                 std::to_string(run.translations) + " times in " + std::to_string(Dispatches) +
	                                 " dispatches");
	Check(run.exact == Dispatches, "the resources of a dispatch differ from a fresh translation of its linked code in " +
	                                   std::to_string(Dispatches - run.exact) + " dispatches");
	Check(run.watched == Dispatches, "the plan does not watch the leaf the dispatch linked");
	Check(program.ahead_call_snapshots != nullptr && program.ahead_call_snapshots->size() == 2u,
	      "the ahead call snapshots keep both alternating leaves");
	const auto& kept_first  = (*program.ahead_call_snapshots)[0];
	const auto& kept_second = (*program.ahead_call_snapshots)[1];
	Check(kept_first != nullptr && kept_second != nullptr &&
	          kept_first->resource_plan != nullptr && kept_second->resource_plan != nullptr &&
	          kept_first->resource_plan != kept_second->resource_plan,
	      "the ahead call snapshots keep distinct non-null resource plans");
	const bool covers_both =
	    (std::ranges::equal(kept_first->function_code, FirstCode) &&
	     std::ranges::equal(kept_second->function_code, SecondCode)) ||
	    (std::ranges::equal(kept_first->function_code, SecondCode) &&
	     std::ranges::equal(kept_second->function_code, FirstCode));
	Check(covers_both, "the ahead call snapshots cover both first and second leaves");
	const auto before_republish = program.ahead_call_snapshot;
	program.PublishAheadCallSnapshot();
	Check(program.ahead_call_snapshot == before_republish,
	      "publishing an unchanged ahead call snapshot reuses the existing snapshot");

	Memory memory {{FirstLeaf, FirstCode}, {SecondLeaf, SecondCode}};
	const auto user_data = UserData(SecondLeaf);
	const IR::SrtRuntime runtime {.user_data = user_data, .userdata = &memory, .read_specialization_memory = ReadMemory};
	Check(Fresh(stage, FirstCode, runtime) != Fresh(stage, SecondCode, runtime),
	      "the two linked codes bind the same buffers, so the plan would not matter");
}

void LinkingsFirstSeenInGame() {
	Stage   stage;
	Program program;
	Precook(stage, program, FirstCode);
	const auto run = Alternate(stage, program);
	Check(run.translations == 1, "a linked code the precook did not cover translated " + std::to_string(run.translations) +
	                                 " times instead of once");
	Check(run.exact == Dispatches, "the resources of a dispatch differ from a fresh translation of its linked code");
}

void PlanCap() {
	Stage   stage;
	Program program;
	Precook(stage, program, FirstCode);
	for (uint32_t index = 0; index < Program::LinkedPlanCap + 8u; index++) {
		program.KeepLinkedPlan(std::vector<uint32_t> {index, index + 1u}, std::make_shared<IR::ResourcePlan>());
	}
	program.KeepLinkedPlan(std::vector<uint32_t> {0u, 1u}, std::make_shared<IR::ResourcePlan>());
	program.KeepLinkedPlan(FirstCode, std::make_shared<IR::ResourcePlan>());
	Check(program.linked_plans.size() == Program::LinkedPlanCap, "the kept plans grow past their cap");
	Check(std::ranges::count_if(program.linked_plans, [](const Program::LinkedPlan& kept) {
		      return kept.function_code == std::vector<uint32_t> {0u, 1u};
	      }) == 1,
	      "a linked code is kept twice");
	Check(std::ranges::none_of(program.linked_plans,
	                           [](const Program::LinkedPlan& kept) { return kept.function_code == FirstCode; }),
	      "the plan in use is also kept aside");
}

void UnlockedRefreshAndResolveOverlap() {
	Stage   stage;
	Program program;
	Precook(stage, program, FirstCode);
	Precook(stage, program, SecondCode);
	Check(program.ahead_call_snapshot != nullptr, "precook publishes an ahead call snapshot");

	Memory           memory {{FirstLeaf, FirstCode}, {SecondLeaf, SecondCode}};
	std::mutex       program_lock;
	std::atomic_bool stop {false};
	std::atomic_bool resolver_failed {false};
	std::atomic_uint resolved {0};

	std::thread resolver([&] {
		IR::UsePlanScratchSlot(0u);
		while (!stop.load(std::memory_order_relaxed)) {
			std::shared_ptr<const Program::AheadCallSnapshot> snapshot;
			std::shared_ptr<const IR::ResourcePlan>           plan;
			{
				std::lock_guard guard(program_lock);
				snapshot = program.ahead_call_snapshot;
				plan     = program.resource_plan;
			}
			if (!snapshot || !plan) continue;
			const auto           user_data = UserData(FirstLeaf);
			const IR::SrtRuntime runtime {.user_data                  = user_data,
			                              .userdata                   = &memory,
			                              .read_specialization_memory = ReadMemory,
			                              .call_words                 = snapshot->call_words,
			                              .source_reads               = &snapshot->source_reads};
			IR::ResourceSnapshot       resources;
			IR::ResourceSpecialization specialization;
			if (!IR::MaterializeResources(*plan, runtime, resources, specialization)) {
				Check(false, "resolve materializes resources against immutable held plan");
				resolver_failed.store(true, std::memory_order_relaxed);
				break;
			}
			{
				std::lock_guard guard(program_lock);
				const bool same_call_state =
				    program.ahead_call_snapshot == snapshot && program.resource_plan.get() == plan.get();
				if (same_call_state) {
					(void)program.ShareModule(specialization, resources, 0u, true, snapshot->function_code);
				}
			}
			resolved.fetch_add(1, std::memory_order_relaxed);
		}
	});

	IR::UsePlanScratchSlot(2u);
	for (uint32_t iter = 0;
	     iter < 64u || (resolved.load(std::memory_order_relaxed) == 0u &&
	                    !resolver_failed.load(std::memory_order_relaxed) && iter < (1u << 20u));
	     ++iter) {
		const bool           first     = iter % 2u == 0u;
		const auto           user_data = UserData(first ? FirstLeaf : SecondLeaf);
		const IR::SrtRuntime runtime {.user_data                  = user_data,
		                              .userdata                   = &memory,
		                              .read_specialization_memory = ReadMemory,
		                              .source_reads               = &program.call_source->reads};
		bool changed = program.RefreshCallSource(runtime);
		if (changed) {
			std::lock_guard guard(program_lock);
			if (program.RestoreLinkedPlan()) changed = false;
		}
		if (!changed) {
			IR::ResourceSnapshot       resources;
			IR::ResourceSpecialization specialization;
			Check(IR::MaterializeResources(*program.resource_plan, runtime, resources, specialization),
			      "unlocked execute materializes against current plan");
			std::lock_guard guard(program_lock);
			program.PublishAheadCallSnapshot();
		}
	}
	stop.store(true, std::memory_order_relaxed);
	resolver.join();
	Check(resolved.load(std::memory_order_relaxed) > 0u, "resolver ran concurrently with unlocked refresh");
}

void CallBytesRefuseGpuWrites() {
	GuestReadLog              reads;
	std::array<uint32_t, 0>   empty {};
	Check(!reads.ReadCallBytes(FirstLeaf, empty) && reads.Failed() &&
	          reads.Refusal() == AheadRefusal::Calls,
	      "empty call-byte read fails with AheadRefusal::Calls");
}

}

extern "C" int RunKytyLinkedPlanSwitchTest(int, char**) {
	PrecookedLinkings();
	LinkingsFirstSeenInGame();
	PlanCap();
	UnlockedRefreshAndResolveOverlap();
	CallBytesRefuseGpuWrites();
	const int failures = g_failures.load(std::memory_order_relaxed);
	if (failures != 0) {
		std::fprintf(stderr, "kyty_shim_linked_plan_switch: %d failed\n", failures);
		return 1;
	}
	std::printf("kyty_shim_linked_plan_switch: ok\n");
	return 0;
}
