#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/drawTemplates.h"
#include "graphics/host_gpu/renderer/thinExecute.h"
#include "graphics/host_gpu/renderer/render.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace IR = Libs::Graphics::ShaderRecompiler::IR;
using Thin::Refusal;
using BindingKind = IR::DescriptorBindingKind;

constexpr const char* Name = "kyty_shim_thin_execute";

uint32_t g_failures = 0;
uint32_t g_checks   = 0;

void Check(bool value, const std::string& what) {
	g_checks++;
	if (value) return;
	if (g_failures++ < 32) std::fprintf(stderr, "%s: FAILED: %s\n", Name, what.c_str());
}

HW::CsStageRegisters Registers() {
	HW::CsStageRegisters regs;
	regs.data_addr    = 0x0000'0012'3456'7000ull;
	regs.num_thread_x = 64;
	regs.num_thread_y = 1;
	regs.num_thread_z = 1;
	regs.vgprs        = 12;
	regs.float_mode   = 0xc0;
	regs.wave_size    = 64;
	regs.user_sgpr    = 8;
	regs.lds_size     = 16;
	return regs;
}

void Keys() {
	const auto regs = Registers();
	const auto base = Thin::MakeDispatchKey(regs, 7, 0x41, false, Thin::OperationKind::Direct);
	Check(base == Thin::MakeDispatchKey(regs, 7, 0x41, false, Thin::OperationKind::Direct), "key is deterministic");
	Check(Thin::DispatchKeyHash {}(base) ==
	          Thin::DispatchKeyHash {}(Thin::MakeDispatchKey(regs, 7, 0x41, false, Thin::OperationKind::Direct)),
	      "hash is deterministic");
	std::vector<Thin::DispatchKey> variants;
	const auto with = [&](auto change) {
		auto copy = regs;
		change(copy);
		variants.push_back(Thin::MakeDispatchKey(copy, 7, 0x41, false, Thin::OperationKind::Direct));
	};
	with([](auto& r) { r.data_addr += 0x100; });
	with([](auto& r) { r.num_thread_x = 32; });
	with([](auto& r) { r.num_thread_y = 2; });
	with([](auto& r) { r.num_thread_z = 2; });
	with([](auto& r) { r.vgprs = 13; });
	with([](auto& r) { r.priority = 1; });
	with([](auto& r) { r.float_mode = 0xf0; });
	with([](auto& r) { r.dx10_clamp = true; });
	with([](auto& r) { r.debug_mode = true; });
	with([](auto& r) { r.ieee_mode = true; });
	with([](auto& r) { r.require_forward_progress = true; });
	with([](auto& r) { r.fp16_overflow = true; });
	with([](auto& r) { r.threadgroup_configuration = true; });
	with([](auto& r) { r.wave_size = 32; });
	with([](auto& r) { r.scratch_en = true; });
	with([](auto& r) { r.user_sgpr = 9; });
	with([](auto& r) { r.tgid_x_en = true; });
	with([](auto& r) { r.tgid_y_en = true; });
	with([](auto& r) { r.tgid_z_en = true; });
	with([](auto& r) { r.tg_size_en = true; });
	with([](auto& r) { r.tidig_comp_cnt = 2; });
	with([](auto& r) { r.lds_size = 17; });
	with([](auto& r) { r.shared_vgprs = 3; });
	variants.push_back(Thin::MakeDispatchKey(regs, 8, 0x41, false, Thin::OperationKind::Direct));
	variants.push_back(Thin::MakeDispatchKey(regs, 7, 0x61, false, Thin::OperationKind::Direct));
	variants.push_back(Thin::MakeDispatchKey(regs, 7, 0x41, true, Thin::OperationKind::Direct));
	variants.push_back(Thin::MakeDispatchKey(regs, 7, 0x41, false, Thin::OperationKind::Indirect));
	for (size_t i = 0; i < variants.size(); ++i) {
		Check(!(variants[i] == base), "register change " + std::to_string(i) + " changes the key");
		for (size_t j = i + 1; j < variants.size(); ++j) {
			Check(!(variants[i] == variants[j]), "keys " + std::to_string(i) + " and " + std::to_string(j) + " differ");
		}
	}
}

Thin::ProgramFacts Ready() {
	Thin::ProgramFacts facts;
	facts.pipeline_ready = true;
	facts.push_layout    = true;
	return facts;
}

void Classification() {
	Check(Thin::Classify(Ready()) == 0, "a ready program with push data only is thin");
	Check(Thin::Classify({}) == (Thin::Bit(Refusal::PipelineWait) | Thin::Bit(Refusal::PushLayout)),
	      "unknown pipeline and push layout are refused");
	struct Case {
		const char* what;
		void (*change)(Thin::ProgramFacts&);
		Thin::RefusalMask expected;
		Thin::Owner       owner;
	};
	const Case cases[] = {
	    {"specialization reads", [](auto& f) { f.specialization_reads = true; }, Thin::Bit(Refusal::Specialized), Thin::Owner::B},
	    {"descriptor specialization", [](auto& f) { f.descriptor_specialization = true; }, Thin::Bit(Refusal::Specialized), Thin::Owner::B},
	    {"pipeline wait", [](auto& f) { f.pipeline_ready = false; }, Thin::Bit(Refusal::PipelineWait), Thin::Owner::B},
	    {"buffers", [](auto& f) { f.buffers = true; }, Thin::Bit(Refusal::CpuBuffers), Thin::Owner::A},
	    {"flattened SRT", [](auto& f) { f.flattened_srt = true; }, Thin::Bit(Refusal::CpuSrt), Thin::Owner::A},
	    {"memory access", [](auto& f) { f.memory_access = true; }, Thin::Bit(Refusal::MemorySync), Thin::Owner::A},
	    {"GPU flat loads", [](auto& f) { f.gpu_flat_loads = true; }, Thin::Bit(Refusal::GpuFlatLoads), Thin::Owner::A},
	    {"images", [](auto& f) { f.images = true; }, Thin::Bit(Refusal::CpuImages), Thin::Owner::E},
	    {"image tables", [](auto& f) { f.image_tables = true; }, Thin::Bit(Refusal::ImageTables), Thin::Owner::E},
	    {"image heap", [](auto& f) { f.image_heap = true; }, Thin::Bit(Refusal::ImageHeap), Thin::Owner::E},
	    {"samplers", [](auto& f) { f.samplers = true; }, Thin::Bit(Refusal::CpuSamplers), Thin::Owner::E},
	    {"indirect args", [](auto& f) { f.indirect_args_on_cpu = true; }, Thin::Bit(Refusal::IndirectArgs), Thin::Owner::D},
	    {"LDS storage", [](auto& f) { f.lds_storage = true; }, Thin::Bit(Refusal::SharedMemory), Thin::Owner::C},
	    {"GDS", [](auto& f) { f.gds = true; }, Thin::Bit(Refusal::Gds), Thin::Owner::C},
	    {"ray tracing", [](auto& f) { f.ray_tracing = true; }, Thin::Bit(Refusal::RayTracing), Thin::Owner::C},
	    {"write targets", [](auto& f) { f.write_targets = true; }, Thin::Bit(Refusal::WriteTargets), Thin::Owner::C},
	    {"uniform fill", [](auto& f) { f.uniform_fill = true; }, Thin::Bit(Refusal::CpuConsumed), Thin::Owner::C},
	    {"consumed", [](auto& f) { f.consumed_on_cpu = true; }, Thin::Bit(Refusal::CpuConsumed), Thin::Owner::C},
	    {"ordered append", [](auto& f) { f.ordered_append = true; }, Thin::Bit(Refusal::OrderedAppend), Thin::Owner::C},
	    {"checks", [](auto& f) { f.checked = true; }, Thin::Bit(Refusal::Checks), Thin::Owner::C},
	    {"push layout", [](auto& f) { f.push_layout = false; }, Thin::Bit(Refusal::PushLayout), Thin::Owner::C},
	};
	for (const auto& test: cases) {
		auto facts = Ready();
		test.change(facts);
		const auto refusals = Thin::Classify(facts);
		Check(refusals == test.expected, std::string(test.what) + " gives exactly its refusal");
		Check(Thin::OwnerMask(refusals) == 1u << static_cast<uint32_t>(test.owner),
		      std::string(test.what) + " belongs to its owner");
	}
	const auto with_kind = [](BindingKind kind, bool memory_access = false, bool memory_ready = false) {
		auto facts            = Ready();
		facts.descriptor_mask = uint64_t {1} << static_cast<uint32_t>(kind);
		facts.memory_access   = memory_access;
		facts.memory_ready    = memory_ready;
		return Thin::Classify(facts);
	};
	Check(with_kind(BindingKind::Buffers) == Thin::Bit(Refusal::CpuBuffers), "buffer binding");
	Check(with_kind(BindingKind::UniformBuffers) == Thin::Bit(Refusal::CpuBuffers), "uniform binding");
	Check(with_kind(BindingKind::FlattenedSrt) == Thin::Bit(Refusal::CpuSrt), "flattened SRT binding");
	Check(with_kind(BindingKind::Samplers) == Thin::Bit(Refusal::CpuSamplers), "sampler binding");
	for (uint32_t kind = IR::FirstImageBinding; kind < static_cast<uint32_t>(BindingKind::Samplers); ++kind) {
		Check(with_kind(static_cast<BindingKind>(kind)) == Thin::Bit(Refusal::CpuImages),
		      "image binding " + std::to_string(kind));
	}
	Check(with_kind(BindingKind::Gds) == Thin::Bit(Refusal::Gds), "GDS binding");
	Check(with_kind(BindingKind::SharedMemory) == Thin::Bit(Refusal::SharedMemory), "shared memory binding");
	Check(with_kind(BindingKind::ShaderData) == Thin::Bit(Refusal::PushLayout), "shader data binding");
	Check(with_kind(BindingKind::MipStats) == Thin::Bit(Refusal::Instrumentation), "mip statistics binding");
	const BindingKind named[] = {BindingKind::Buffers,      BindingKind::UniformBuffers, BindingKind::FlattenedSrt,
	                             BindingKind::Samplers,     BindingKind::Gds,            BindingKind::SharedMemory,
	                             BindingKind::ShaderData,   BindingKind::MipStats,       BindingKind::FaultBuffer,
#if defined(ANYPS5_KYTY)
	                             BindingKind::PackedTargets,
#endif
	};
	uint32_t other = 0;
	for (uint32_t kind = 0; kind < static_cast<uint32_t>(BindingKind::Count); ++kind) {
		const bool image = kind >= IR::FirstImageBinding && kind < static_cast<uint32_t>(BindingKind::Samplers);
		if (image || std::ranges::find(named, static_cast<BindingKind>(kind)) != std::end(named)) continue;
		other++;
		const auto binding = static_cast<BindingKind>(kind);
		Check(with_kind(binding) == Thin::Bit(Refusal::MemorySync), "other binding " + std::to_string(kind));
		Check(with_kind(binding, true) == Thin::Bit(Refusal::MemorySync), "other binding with memory");
		Check(with_kind(binding, true, true) == 0, "other binding once memory is ready");
	}
	std::printf("%s: %u other binding kinds wait for memory readiness\n", Name, other);
	Check(with_kind(BindingKind::FaultBuffer) == Thin::Bit(Refusal::Instrumentation), "loop guard fault buffer");
	Check(with_kind(BindingKind::FaultBuffer, true) == Thin::Bit(Refusal::MemorySync), "fault buffer with memory");
	Check(with_kind(BindingKind::FaultBuffer, true, true) == 0, "fault buffer once memory is ready");
	auto heap_pipeline = Ready();
	Thin::NotePipeline(heap_pipeline, true, true);
	Check(Thin::Classify(heap_pipeline) == Thin::Bit(Refusal::ImageHeap),
	      "a ready pipeline that reads the image heap waits for E, not for a pipeline");
	auto missing = Ready();
	Thin::NotePipeline(missing, false, false);
	Check(Thin::Classify(missing) == Thin::Bit(Refusal::PipelineWait), "a missing pipeline is a pipeline wait");
	auto bound_heap       = Ready();
	bound_heap.image_heap = true;
	Thin::NotePipeline(bound_heap, true, false);
	Check(bound_heap.image_heap && Thin::Classify(bound_heap) == Thin::Bit(Refusal::ImageHeap),
	      "a heap image seen in the program stays a heap access");
	struct CpuDescriptor {
		const char* what;
		void (*change)(Thin::ProgramFacts&);
		Refusal     refusal;
	};
	const CpuDescriptor cpu_descriptors[] = {
	    {"buffers", [](auto& f) { f.buffers = true; }, Refusal::CpuBuffers},
	    {"flattened SRT", [](auto& f) { f.flattened_srt = true; }, Refusal::CpuSrt},
	    {"images", [](auto& f) { f.images = true; }, Refusal::CpuImages},
	    {"image tables", [](auto& f) { f.image_tables = true; }, Refusal::ImageTables},
	    {"image heap", [](auto& f) { f.image_heap = true; }, Refusal::ImageHeap},
	    {"samplers", [](auto& f) { f.samplers = true; }, Refusal::CpuSamplers},
	};
	for (const auto& cpu: cpu_descriptors) {
		for (const bool reads: {false, true}) {
			auto facts                      = Ready();
			facts.specialization_reads      = reads;
			facts.descriptor_specialization = !reads;
			cpu.change(facts);
			Check(Thin::Classify(facts) == (Thin::Bit(cpu.refusal) | Thin::Bit(Refusal::SpecializedBehind)),
			      std::string("a specialization on ") + cpu.what + " the CPU binds is behind their owner");
		}
	}
	struct Visible {
		const char* what;
		void (*change)(Thin::ProgramFacts&);
		Refusal     refusal;
	};
	const Visible visible[] = {
	    {"memory access", [](auto& f) { f.memory_access = true; }, Refusal::MemorySync},
	    {"GPU flat loads", [](auto& f) { f.gpu_flat_loads = true; }, Refusal::GpuFlatLoads},
	    {"indirect args", [](auto& f) { f.indirect_args_on_cpu = true; }, Refusal::IndirectArgs},
	    {"push layout", [](auto& f) { f.push_layout = false; }, Refusal::PushLayout},
	    {"pipeline wait", [](auto& f) { f.pipeline_ready = false; }, Refusal::PipelineWait},
	};
	for (const auto& other: visible) {
		auto facts                 = Ready();
		facts.specialization_reads = true;
		other.change(facts);
		Check(Thin::Classify(facts) == (Thin::Bit(other.refusal) | Thin::Bit(Refusal::Specialized)),
		      std::string("a specialization next to ") + other.what + " stays a refusal of B");
	}
	uint32_t specialized_shapes = 0;
	for (uint32_t shape = 0; shape < (1u << 8u); ++shape) {
		auto facts                      = Ready();
		facts.specialization_reads      = (shape & 1u) != 0;
		facts.descriptor_specialization = (shape & 2u) != 0;
		for (uint32_t index = 0; index < std::size(cpu_descriptors); ++index) {
			if ((shape >> (index + 2u)) & 1u) cpu_descriptors[index].change(facts);
		}
		if (!facts.specialization_reads && !facts.descriptor_specialization) continue;
		specialized_shapes++;
		const auto refusals = Thin::Classify(facts);
		const auto b        = refusals & (Thin::Bit(Refusal::Specialized) | Thin::Bit(Refusal::SpecializedBehind));
		Check(refusals != 0 && (b == Thin::Bit(Refusal::Specialized) || b == Thin::Bit(Refusal::SpecializedBehind)),
		      "a specialized program is never thin and is counted once by B (shape " + std::to_string(shape) + ")");
	}
	Check(specialized_shapes == 192, "every specialized shape was classified");
	auto many            = Ready();
	many.buffers         = true;
	many.images          = true;
	many.indirect_args_on_cpu = true;
	many.gds             = true;
	const auto refusals = Thin::Classify(many);
	Check(Thin::OwnerMask(refusals) == ((1u << static_cast<uint32_t>(Thin::Owner::A)) |
	                                    (1u << static_cast<uint32_t>(Thin::Owner::C)) |
	                                    (1u << static_cast<uint32_t>(Thin::Owner::D)) |
	                                    (1u << static_cast<uint32_t>(Thin::Owner::E))),
	      "owners of several refusals");
	for (uint32_t index = 0; index < Thin::RefusalCount; ++index) {
		Check(Thin::RefusalName(static_cast<Refusal>(index)) != "?", "refusal " + std::to_string(index) + " is named");
	}
	Check(Thin::RefusalOwner(Refusal::SpecializedBehind) == Thin::Owner::B &&
	          Thin::RefusalName(Refusal::SpecializedBehind) == "specialized behind A or E",
	      "a specialization behind A or E is still B's");
	Check(Thin::RefusalOwner(Refusal::VertexBuffers) == Thin::Owner::A &&
	          Thin::RefusalOwner(Refusal::IndexBuffer) == Thin::Owner::A &&
	          Thin::RefusalOwner(Refusal::Targets) == Thin::Owner::C &&
	          Thin::RefusalOwner(Refusal::MeshDraw) == Thin::Owner::C,
	      "draw refusals belong to their owners");
	Check(Thin::RefusalName(Refusal::MeshDraw) == "mesh draw" && Thin::RefusalName(Refusal::Targets) == "targets" &&
	          Thin::RefusalName(Refusal::Count) == "?",
	      "names follow the refusal order");
}

void Description() {
	IR::CompiledShaderInfo       program;
	IR::ResourceSnapshot         snapshot;
	IR::ResourceSpecialization   specialization;
	auto facts = Thin::DescribeProgram(program, snapshot, specialization);
	Check(!facts.buffers && !facts.images && !facts.samplers && !facts.memory_access && !facts.image_heap &&
	          !facts.flattened_srt && !facts.specialization_reads && !facts.gpu_flat_loads && !facts.uniform_fill &&
	          !facts.gds && !facts.ray_tracing && !facts.write_targets && !facts.image_tables &&
	          !facts.descriptor_specialization,
	      "an empty program has no resources");
	specialization.buffers.emplace_back();
	Check(Thin::DescribeProgram(program, snapshot, specialization).descriptor_specialization,
	      "a module specialized on a buffer descriptor is seen");
	specialization = {};
	specialization.images.emplace_back();
	Check(Thin::DescribeProgram(program, snapshot, specialization).descriptor_specialization,
	      "a module specialized on an image descriptor is seen");
	specialization = {};
	specialization.samplers.emplace_back();
	Check(Thin::DescribeProgram(program, snapshot, specialization).descriptor_specialization,
	      "a module specialized on a sampler descriptor is seen");
	specialization = {};
	program.info.buffers.emplace_back();
	Check(Thin::DescribeProgram(program, snapshot, specialization).buffers, "a buffer is seen");
	program.info.buffers.back().indirect_write_table = true;
	Check(Thin::DescribeProgram(program, snapshot, specialization).write_targets, "an indirect write table is a write target");
	program.info.buffers.clear();
	program.info.images.emplace_back();
	program.info.images.back().heap = true;
	facts = Thin::DescribeProgram(program, snapshot, specialization);
	Check(facts.image_heap && !facts.images, "a heap image is a heap access, not a bound image");
	program.info.images.back().heap           = false;
	program.info.images.back().table_capacity = 4;
	facts = Thin::DescribeProgram(program, snapshot, specialization);
	Check(facts.images && facts.image_tables, "a table image is a bound image in a table");
	program.info.images.clear();
	program.info.uses_dma = true;
	Check(Thin::DescribeProgram(program, snapshot, specialization).memory_access, "DMA is memory access");
	program.info.uses_dma = false;
	program.has_address_writes = true;
	Check(Thin::DescribeProgram(program, snapshot, specialization).memory_access, "address writes are memory access");
	program.has_address_writes = false;
	program.info.self_sized_buffers.emplace_back();
	Check(Thin::DescribeProgram(program, snapshot, specialization).write_targets, "a self-sized buffer is a write target");
	program.info.self_sized_buffers.clear();
	program.info.ray_query = true;
	Check(Thin::DescribeProgram(program, snapshot, specialization).ray_tracing, "ray queries are ray tracing");
	program.info.ray_query = false;
	snapshot.flattened_srt.push_back(1);
	snapshot.specialization_reads.emplace_back(0x1000, 4);
	snapshot.gpu_flat_loads.push_back({});
	snapshot.uniform_fill.kind = IR::UniformFillKind::Buffer;
	facts = Thin::DescribeProgram(program, snapshot, specialization);
	Check(facts.flattened_srt && facts.specialization_reads && facts.gpu_flat_loads && facts.uniform_fill,
	      "snapshot contents are seen");
}

struct Layout {
	uint32_t              base       = 0;
	std::vector<uint32_t> registers;
	bool                  threads    = false;
	bool                  ray_query  = false;
	uint32_t              buffers    = 0;
	uint32_t              extra      = 0;
	uint32_t              start      = 0;
};

IR::CompiledShaderInfo Program(const Layout& layout) {
	IR::CompiledShaderInfo program;
	program.user_data_base           = layout.base;
	program.info.user_data_registers = layout.registers;
	auto& bindings                   = program.bindings;
	bindings.memory_offset_dword     = static_cast<uint32_t>(layout.registers.size());
	if (layout.threads) {
		bindings.dispatch_thread_dword = bindings.memory_offset_dword;
		bindings.memory_offset_dword += IR::DispatchExtentDwords;
	}
	if (layout.ray_query) {
		bindings.ray_query_dword = bindings.memory_offset_dword;
		bindings.memory_offset_dword += 2u;
	}
	bindings.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)] = layout.buffers;
	bindings.clip_plane_dwords                                            = layout.extra;
	bindings.push_data_start_dword = IR::PushData::StartFor(layout.start, bindings.ShaderDataDwords());
	return program;
}

std::vector<uint32_t> ReferenceShaderData(const IR::CompiledShaderInfo& program, const std::vector<uint32_t>& user_data,
                                          const uint32_t (&threads)[3], uint64_t extent_address) {
	std::vector<uint32_t> shader_data;
	for (const auto reg: program.info.user_data_registers) {
		shader_data.push_back(user_data[reg - program.user_data_base]);
	}
	shader_data.resize(program.bindings.ShaderDataDwords());
	if (program.bindings.dispatch_thread_dword != IR::PushData::NoStart) {
		auto* words = shader_data.data() + program.bindings.dispatch_thread_dword;
		std::ranges::transform(threads, words, IR::DispatchExtentWord);
		words[IR::DispatchExtentAddressDword]      = static_cast<uint32_t>(extent_address);
		words[IR::DispatchExtentAddressDword + 1u] = static_cast<uint32_t>(extent_address >> 32u);
	}
	return shader_data;
}

IR::PushData ReferencePush(const IR::CompiledShaderInfo& program, const std::vector<uint32_t>& shader_data) {
	IR::PushData push;
	if (program.bindings.UsesPushData()) {
		std::ranges::copy(shader_data, push.dwords.begin() + program.bindings.push_data_start_dword);
	}
	return push;
}

void PushPacking() {
	std::mt19937 random(0x7417u);
	const auto   next = [&] { return static_cast<uint32_t>(random()); };
	uint32_t     planned = 0;
	uint32_t     refused = 0;
	for (uint32_t round = 0; round < 20000; ++round) {
		Layout layout;
		layout.base           = next() % 3u;
		const uint32_t sgprs  = 1u + next() % 16u;
		const uint32_t count  = next() % (sgprs + 1u);
		for (uint32_t i = 0; i < count; ++i) {
			layout.registers.push_back(layout.base + next() % (sgprs + 2u));
		}
		layout.threads   = next() % 2u == 0;
		layout.ray_query = next() % 8u == 0;
		layout.buffers   = next() % 6u == 0 ? 1u + next() % 3u : 0u;
		layout.extra     = next() % 8u == 0 ? 1u : 0u;
		layout.start     = next() % 4u == 0 ? 6u : 0u;
		const auto program = Program(layout);
		std::vector<uint32_t> user_data(layout.base + sgprs + 2u);
		for (auto& word: user_data) word = next();
		const uint32_t threads[3] {next() % 4096u, next() % 64u, next() % 8u};
		Thin::PushPlan plan;
		const bool     fits_registers = std::ranges::all_of(layout.registers, [&](uint32_t reg) {
            return reg - layout.base < sgprs;
        });
		const bool expected = fits_registers && !layout.ray_query && layout.buffers == 0 && layout.extra == 0;
		const bool made     = Thin::MakePushPlan(program, sgprs, plan);
		Check(made == expected, "push plan accepted exactly the plain layouts (round " + std::to_string(round) + ")");
		if (!made) {
			refused++;
			continue;
		}
		planned++;
		plan.extent_address       = (uint64_t {next()} << 32u | next()) & ~uint64_t {3};
		const auto reference_data = ReferenceShaderData(program, user_data, threads, plan.extent_address);
		const auto reference      = ReferencePush(program, reference_data);
		IR::PushData packed;
		Thin::PackPushData(plan, std::span<const uint32_t> {user_data.data(), sgprs}, threads, packed);
		Check(packed.dwords == reference.dwords, "packed push data equals the full path (round " + std::to_string(round) + ")");
		Check(Thin::SamePushData(plan, reference_data, packed), "the learning check accepts the full path data");
		if (!reference_data.empty()) {
			auto changed = reference_data;
			changed[next() % changed.size()] ^= 0x10u;
			Check(!Thin::SamePushData(plan, changed, packed), "the learning check sees a changed word");
			changed = reference_data;
			changed.push_back(0);
			Check(!Thin::SamePushData(plan, changed, packed), "the learning check sees an extra word");
		}
	}
	Check(planned > 1000 && refused > 1000, "both plain and refused layouts were drawn");
	std::printf("%s: push layouts: %u planned, %u refused\n", Name, planned, refused);
}

void Table() {
	static_assert(!std::is_copy_constructible_v<Thin::DispatchTable> &&
	              !std::is_move_constructible_v<Thin::DispatchTable>);
	Thin::DispatchTable table;
	const auto          key = Thin::MakeDispatchKey(Registers(), 1, 0x41, false, Thin::OperationKind::Direct);
	Check(table.Find(key, 10) == nullptr, "an unknown key is not served");
	Thin::DispatchEntry entry;
	entry.learned          = 10;
	entry.plan.shader_hash = 0x1234;
	table.Learn(key, entry);
	const auto* found = table.Find(key, 10);
	Check(found != nullptr && found->plan.shader_hash == 0x1234, "a learned key is found");
	Check(table.Find(key, 11) == found, "repeated lookup hits the MRU entry");
	Check(table.Find(key, 10 + Thin::DispatchTable::RelearnFrames - 1) == found, "a recent entry is kept");
	Check(table.Find(key, 10 + Thin::DispatchTable::RelearnFrames) == nullptr, "an old entry is learned again");
	Check(table.Find(key, 10) == found, "valid lookup repopulates MRU");
	Check(table.Find(key, 9) == nullptr, "a frame counter that went back learns again");
	entry.refusals = Thin::Bit(Refusal::CpuImages);
	table.Learn(key, entry);
	found = table.Find(key, 11);
	Check(found != nullptr && found->refusals == Thin::Bit(Refusal::CpuImages), "learning again replaces the entry");
	auto regs_b      = Registers();
	regs_b.data_addr = 0x2000;
	const auto key_b = Thin::MakeDispatchKey(regs_b, 1, 0x41, false, Thin::OperationKind::Direct);
	Thin::DispatchEntry entry_b;
	entry_b.learned          = 11;
	entry_b.plan.shader_hash = 0x5678;
	table.Learn(key_b, entry_b);
	const auto* found_a = table.Find(key, 12);
	const auto* found_b = table.Find(key_b, 12);
	Check(found_a != nullptr && found_a->plan.shader_hash == 0x1234 &&
	          found_b != nullptr && found_b->plan.shader_hash == 0x5678,
	      "alternating lookups switch MRU cleanly");
	Check(table.Find(key, 12) == found_a, "switching back resolves first key");
	table.EraseIf([&](const auto& item) { return item.first == key; });
	Check(table.Find(key, 12) == nullptr, "EraseIf invalidates MRU entry");
	Check(table.Find(key_b, 12) == found_b, "surviving entry remains reachable after EraseIf");
	table.Clear();
	Check(table.Find(key_b, 12) == nullptr, "Clear invalidates MRU entry");
	for (uint64_t i = 0; i < Thin::DispatchTable::MaxEntries; ++i) {
		auto regs      = Registers();
		regs.data_addr = 0x1000 + i * 0x100;
		table.Learn(Thin::MakeDispatchKey(regs, 1, 0x41, false, Thin::OperationKind::Direct), entry);
	}
	Check(table.Size() <= Thin::DispatchTable::MaxEntries, "the table stays bounded");
}

void Counting() {
	Thin::Counters counters;
	counters.NoteServed(Thin::OperationKind::Direct);
	counters.NoteServed(Thin::OperationKind::Direct);
	counters.NoteRefused(Thin::OperationKind::Direct, Thin::Bit(Refusal::CpuImages) | Thin::Bit(Refusal::CpuBuffers));
	counters.NoteRefused(Thin::OperationKind::Direct, Thin::Bit(Refusal::Gds));
	counters.NoteRefused(Thin::OperationKind::Direct,
	                     Thin::Bit(Refusal::CpuBuffers) | Thin::Bit(Refusal::SpecializedBehind));
	counters.NoteRefused(Thin::OperationKind::Indirect, Thin::Bit(Refusal::IndirectArgs));
	counters.NoteRefused(Thin::OperationKind::Draw, Thin::Bit(Refusal::VertexBuffers) | Thin::Bit(Refusal::IndexBuffer));
	counters.NoteRefused(Thin::OperationKind::Draw, Thin::Bit(Refusal::VertexBuffers) | Thin::Bit(Refusal::Targets));
	counters.NoteTime(Thin::OperationKind::Direct, true, 2000);
	counters.NoteTime(Thin::OperationKind::Direct, false, 600000);
	const auto& direct = counters.kinds[0];
	Check(direct.operations == 5 && direct.served == 2, "direct operations and thin ones are counted");
	Check(direct.without_c == 4 && direct.without_cd == 4, "a GDS refusal is C's");
	Check(counters.kinds[1].without_c == 1 && counters.kinds[1].without_cd == 0, "indirect arguments are D's");
	Check(direct.first[static_cast<size_t>(Refusal::CpuBuffers)] == 2 &&
	          direct.first[static_cast<size_t>(Refusal::SpecializedBehind)] == 0 &&
	          direct.refused[static_cast<size_t>(Refusal::SpecializedBehind)] == 1 &&
	          direct.first[static_cast<size_t>(Refusal::CpuImages)] == 0 &&
	          direct.refused[static_cast<size_t>(Refusal::CpuImages)] == 1,
	      "the first refusal follows the dependency order");
	const auto& draws = counters.kinds[static_cast<size_t>(Thin::OperationKind::Draw)];
	Check(draws.operations == 2 && draws.without_c == 1 && draws.without_cd == 1, "draw targets are C's");
	const auto line = counters.Summary(10.0, 2);
	std::printf("%s", line.c_str());
	Check(line.find("[kyty-thin]") == 0, "summary prefix");
	Check(line.find("direct dispatches: 5 (2.5 per frame), thin 2 (40.0 %)") != std::string::npos, "direct summary");
	Check(line.find("specialized behind A or E (B) 1 (first 0)") != std::string::npos,
	      "a specialization behind A or E is named in the summary");
	Check(line.find("us per operation thin 2.00 full 600.00") != std::string::npos, "timing summary");
	Check(line.find("CPU images (E) 1 (first 0)") != std::string::npos, "refusal owner in the summary");
	Check(line.find("indirect args (D) 1 (first 1)") != std::string::npos, "indirect refusal in the summary");
	Check(line.find("draws: 2 (1.0 per frame), thin 0 (0.0 %), without C refusals 50.0 %") != std::string::npos,
	      "draw summary");
	Check(line.find("vertex buffers (A) 2 (first 2), index buffer (A) 1 (first 0), targets (C) 1 (first 0)") !=
	          std::string::npos,
	      "draw refusals in the summary");
}

void BoundDispatch() {
	const auto regs = Registers();
	const auto base = Thin::MakeDispatchKey(regs, 7, 0x41, false, Thin::OperationKind::Direct);
	const uint32_t sgprs_a[] {0x11u, 0x22u, 0x33u, 0x44u};
	const uint32_t sgprs_b[] {0x11u, 0x22u, 0x35u, 0x44u};
	const auto key_a = Thin::MakeBoundDispatchKey(base, sgprs_a);
	const auto key_b = Thin::MakeBoundDispatchKey(base, sgprs_b);
	const auto key_c = Thin::MakeBoundDispatchKey(base, std::span<const uint32_t> {sgprs_a, 3});
	Check(key_a == Thin::MakeBoundDispatchKey(base, sgprs_a), "bound key is deterministic");
	Check(Thin::BoundDispatchKeyHash {}(key_a) ==
	          Thin::BoundDispatchKeyHash {}(Thin::MakeBoundDispatchKey(base, sgprs_a)),
	      "bound key hash is deterministic");
	Check(!(key_a == key_b) && !(key_a == key_c) && !(key_b == key_c),
	      "bound key distinguishes SGPR values and counts");

	auto eligible            = Ready();
	eligible.push_layout     = false;
	eligible.buffers         = true;
	eligible.flattened_srt   = true;
	eligible.images          = true;
	eligible.samplers        = true;
	eligible.specialization_reads      = true;
	eligible.descriptor_specialization = true;
	eligible.descriptor_mask           = (uint64_t {1} << static_cast<uint32_t>(BindingKind::Buffers)) |
	                                     (uint64_t {1} << static_cast<uint32_t>(BindingKind::UniformBuffers)) |
	                                     (uint64_t {1} << static_cast<uint32_t>(BindingKind::FlattenedSrt)) |
	                                     (uint64_t {1} << static_cast<uint32_t>(BindingKind::Samplers)) |
	                                     (uint64_t {1} << static_cast<uint32_t>(BindingKind::ShaderData)) |
	                                     (uint64_t {1} << static_cast<uint32_t>(BindingKind::MipStats)) |
	                                     (uint64_t {1} << static_cast<uint32_t>(BindingKind::FaultBuffer)) |
	                                     (uint64_t {1} << IR::FirstImageBinding);
	eligible.memory_access             = true;
	eligible.indirect_args_on_cpu      = true;
	Check(Thin::CanServeBoundDispatch(eligible),
	      "CPU buffer/SRT/image/sampler/BDA/indirect dispatch with ShaderData, MipStats, and FaultBuffer is bound-eligible");

	const auto reject = [&](auto change, const char* what) {
		auto copy = eligible;
		change(copy);
		Check(!Thin::CanServeBoundDispatch(copy), std::string("bound dispatch rejects ") + what);
	};
	reject([](auto& f) { f.pipeline_ready = false; }, "missing pipeline");
	reject([](auto& f) { f.indexed_buffer_reads = true; }, "indexed buffer reads");
	reject([](auto& f) { f.gpu_flat_loads = true; }, "GPU flat loads");
	{
		auto copy           = eligible;
		copy.gpu_flat_loads = true;
		Check((Thin::Classify(copy) & Thin::Bit(Thin::Refusal::GpuFlatLoads)) != 0 &&
		          !Thin::CanServeBoundDispatch(copy),
		      "bound dispatch classifies GPU flat loads and refuses");
	}
	reject([](auto& f) { f.image_tables = true; }, "image tables");
	{
		auto copy       = eligible;
		copy.image_heap = true;
		Check(Thin::CanServeBoundDispatch(copy), "bound dispatch accepts image heap");
	}
	reject([](auto& f) { f.lds_storage = true; }, "LDS storage");
	reject([](auto& f) { f.gds = true; }, "GDS");
	reject([](auto& f) { f.ray_tracing = true; }, "ray tracing");
	reject([](auto& f) { f.write_targets = true; }, "write targets");
	reject([](auto& f) { f.uniform_fill = true; }, "uniform fill");
	reject([](auto& f) { f.consumed_on_cpu = true; }, "CPU consumed");
	reject([](auto& f) { f.ordered_append = true; }, "ordered append");
	reject([](auto& f) { f.checked = true; }, "checks");
	reject([](auto& f) { f.descriptor_mask |= uint64_t {1} << static_cast<uint32_t>(BindingKind::SharedMemory); },
	       "shared memory descriptor");

	const auto rdisp = Thin::MakeResolvedDispatchKey(0x1234, 0x41u, false, false);
	Check(rdisp == Thin::MakeResolvedDispatchKey(0x1234, 0x41u, false, false),
	      "resolved dispatch key is deterministic");
	Check(Thin::ResolvedDispatchKeyHash {}(rdisp) ==
	          Thin::ResolvedDispatchKeyHash {}(Thin::MakeResolvedDispatchKey(0x1234, 0x41u, false, false)),
	      "resolved dispatch key hash is deterministic");
	Check(!(rdisp == Thin::MakeResolvedDispatchKey(0x1235, 0x41u, false, false)),
	      "resolved dispatch key tracks resource key");
	Check(!(rdisp == Thin::MakeResolvedDispatchKey(0x1234, 0x42u, false, false)),
	      "resolved dispatch key tracks mode");
	Check(!(rdisp == Thin::MakeResolvedDispatchKey(0x1234, 0x41u, true, false)),
	      "resolved dispatch key tracks async compute");
	Check(!(rdisp == Thin::MakeResolvedDispatchKey(0x1234, 0x41u, false, true)),
	      "resolved dispatch key tracks indirect flag");

	const auto program = Program({.base = 0, .registers = {0, 1}, .threads = true, .buffers = 1, .start = 2});
	std::vector<uint32_t> shader_data(program.bindings.ShaderDataDwords(), 0u);
	shader_data[0] = 0xaaaa0001u;
	shader_data[1] = 0xbbbb0002u;
	constexpr uint64_t ExtentAddr = 0x1122334455667788ull;
	shader_data[program.bindings.dispatch_thread_dword + IR::DispatchExtentAddressDword] =
	    static_cast<uint32_t>(ExtentAddr);
	shader_data[program.bindings.dispatch_thread_dword + IR::DispatchExtentAddressDword + 1u] =
	    static_cast<uint32_t>(ExtentAddr >> 32u);
	shader_data[program.bindings.MemorySizeDword()] = 0x1040u;
	Thin::BoundDrawStagePush stage_push;
	Check(Thin::MakeBoundDrawStagePush(program, shader_data, stage_push) && !stage_push.uses_shader_data_buffer &&
	          stage_push.start == 2u && stage_push.dispatch_thread == program.bindings.dispatch_thread_dword,
	      "bound stage push captures full shader data and dispatch thread dword");
	const auto pack_extents = [&](const uint32_t (&t)[3]) {
		auto         local_data = stage_push.shader_data;
		IR::PushData push;
		IR::WriteDispatchExtent(&local_data[stage_push.dispatch_thread], t, ExtentAddr);
		std::ranges::copy(local_data, push.dwords.begin() + stage_push.start);
		return push;
	};
	const auto ref_for = [&](const uint32_t (&t)[3]) {
		return ReferencePush(program, [&] {
			auto copy = shader_data;
			std::ranges::transform(t, copy.begin() + program.bindings.dispatch_thread_dword, IR::DispatchExtentWord);
			return copy;
		}());
	};
	const uint32_t threads[3] {8u, 4u, 2u};
	Check(pack_extents(threads).dwords == ref_for(threads).dwords,
	      "WriteDispatchExtent complements extents and preserves buffer words and extent address");
	const uint32_t zero_threads[3] {0u, 0u, 0u};
	Check(pack_extents(zero_threads).dwords == ref_for(zero_threads).dwords,
	      "WriteDispatchExtent writes zero for zero extents and preserves extent address");

	auto buf_program = Program({.base = 0, .registers = {0}});
	buf_program.bindings.descriptor_mask |= uint64_t {1} << static_cast<uint32_t>(BindingKind::ShaderData);
	buf_program.bindings.push_data_start_dword = IR::PushData::NoStart;
	std::vector<uint32_t> one_word {1u};
	Check(Thin::MakeBoundDrawStagePush(buf_program, one_word, stage_push) && stage_push.uses_shader_data_buffer &&
	          stage_push.shader_data == one_word,
	      "bound stage push accepts ShaderData buffer");
	Check(!Thin::MakeBoundDrawStagePush(buf_program, {}, stage_push), "bound stage push rejects empty ShaderData");
	const auto bad_ray = Program({.base = 0, .registers = {0}, .ray_query = true});
	std::vector<uint32_t> ray_words(bad_ray.bindings.ShaderDataDwords(), 0u);
	Check(!Thin::MakeBoundDrawStagePush(bad_ray, ray_words, stage_push), "bound stage push rejects ray query dwords");
	Check(!Thin::MakeBoundDrawStagePush(program, one_word, stage_push), "bound stage push checks shader data length");
}

void BoundDraw() {
	HW::Shader sh;
	sh.SetEsShaderBase(0x100000);
	sh.SetGsShaderBase(0x200000);
	sh.SetGsUserDataAddress(0, 0x300000);
	sh.SetGsShaderResource2({.user_sgpr = 4});
	sh.SetGsUserSgpr(0, 1u);
	sh.SetGsUserSgpr(1, 2u);
	sh.SetGsUserSgpr(2, 3u);
	sh.SetGsUserSgpr(3, 4u);
	sh.SetPsShaderBase(0x400000);
	sh.SetPsShaderResource2({.user_sgpr = 2});
	sh.SetPsUserSgpr(0, 5u);
	sh.SetPsUserSgpr(1, 6u);

	const uint32_t draw_state   = static_cast<uint32_t>(DrawOffsetSource::DrawState);
	const uint32_t indirect_arg = static_cast<uint32_t>(DrawOffsetSource::IndirectArgs);
	const auto base = Thin::MakeBoundDrawKey(sh, 7, 0x1111, 0x2222, 4, true, 4, false, draw_state);
	Check(base == Thin::MakeBoundDrawKey(sh, 7, 0x1111, 0x2222, 4, true, 4, false, draw_state),
	      "bound draw key is deterministic");
	Check(Thin::BoundDrawKeyHash {}(base) ==
	          Thin::BoundDrawKeyHash {}(
	              Thin::MakeBoundDrawKey(sh, 7, 0x1111, 0x2222, 4, true, 4, false, draw_state)),
	      "bound draw key hash is deterministic");
	Check(!(base == Thin::MakeBoundDrawKey(sh, 8, 0x1111, 0x2222, 4, true, 4, false, draw_state)),
	      "bound draw key tracks map generation");
	Check(!(base == Thin::MakeBoundDrawKey(sh, 7, 0x1112, 0x2222, 4, true, 4, false, draw_state)),
	      "bound draw key tracks context key");
	Check(!(base == Thin::MakeBoundDrawKey(sh, 7, 0x1111, 0x2223, 4, true, 4, false, draw_state)),
	      "bound draw key tracks user config key");
	Check(!(base == Thin::MakeBoundDrawKey(sh, 7, 0x1111, 0x2222, 5, true, 4, false, draw_state)),
	      "bound draw key tracks prim type");
	Check(!(base == Thin::MakeBoundDrawKey(sh, 7, 0x1111, 0x2222, 4, false, 0, false, draw_state)),
	      "bound draw key tracks indexed flag");
	Check(!(base == Thin::MakeBoundDrawKey(sh, 7, 0x1111, 0x2222, 4, true, 2, false, draw_state)),
	      "bound draw key tracks index element size");
	Check(!(base == Thin::MakeBoundDrawKey(sh, 7, 0x1111, 0x2222, 4, true, 4, true, draw_state)),
	      "bound draw key tracks primitive restart");
	Check(!(base == Thin::MakeBoundDrawKey(sh, 7, 0x1111, 0x2222, 4, true, 4, false, indirect_arg)),
	      "bound draw key tracks offset source");
	Check(!(base == Thin::MakeBoundDrawKey(sh, 7, 0x1111, 0x2222, 4, true, 4, false, draw_state, true)),
	      "bound draw key tracks indirect flag");
	Check(!(base == Thin::MakeBoundDrawKey(sh, 7, 0x1111, 0x2222, 4, true, 4, false, draw_state, true,
	                                       {.vertex = 3, .instance = 4})),
	      "bound draw key tracks indirect offsets");
	{
		auto changed = sh;
		changed.SetPsUserSgpr(1, 99u);
		Check(!(base ==
		        Thin::MakeBoundDrawKey(changed, 7, 0x1111, 0x2222, 4, true, 4, false, draw_state)),
		      "bound draw key tracks PS user SGPRs");
	}
	{
		auto changed = sh;
		changed.SetGsUserSgpr(3, 99u);
		Check(!(base ==
		        Thin::MakeBoundDrawKey(changed, 7, 0x1111, 0x2222, 4, true, 4, false, draw_state)),
		      "bound draw key tracks GS user SGPRs");
	}

	auto eligible                      = Ready();
	eligible.push_layout               = false;
	eligible.buffers                   = true;
	eligible.flattened_srt             = true;
	eligible.images                    = true;
	eligible.samplers                  = true;
	eligible.specialization_reads      = true;
	eligible.descriptor_specialization = true;
	eligible.descriptor_mask           = (uint64_t {1} << static_cast<uint32_t>(BindingKind::Buffers)) |
	                                     (uint64_t {1} << static_cast<uint32_t>(BindingKind::UniformBuffers)) |
	                                     (uint64_t {1} << static_cast<uint32_t>(BindingKind::FlattenedSrt)) |
	                                     (uint64_t {1} << static_cast<uint32_t>(BindingKind::Samplers)) |
	                                     (uint64_t {1} << static_cast<uint32_t>(BindingKind::ShaderData)) |
	                                     (uint64_t {1} << static_cast<uint32_t>(BindingKind::MipStats)) |
	                                     (uint64_t {1} << static_cast<uint32_t>(BindingKind::FaultBuffer)) |
	                                     (uint64_t {1} << IR::FirstImageBinding);
	eligible.memory_access             = true;
	eligible.indirect_args_on_cpu      = true;
	Check(Thin::CanServeBoundDraw(eligible),
	      "CPU draw with ShaderData, MipStats, FaultBuffer, BDA, and indirect args is eligible");

	const auto reject = [&](auto change, const char* what) {
		auto copy = eligible;
		change(copy);
		Check(!Thin::CanServeBoundDraw(copy), std::string("bound draw rejects ") + what);
	};
	reject([](auto& f) { f.pipeline_ready = false; }, "missing pipeline");
	reject([](auto& f) { f.indexed_buffer_reads = true; }, "indexed buffer reads");
	reject([](auto& f) { f.gpu_flat_loads = true; }, "GPU flat loads");
	{
		auto copy           = eligible;
		copy.gpu_flat_loads = true;
		Check((Thin::Classify(copy) & Thin::Bit(Thin::Refusal::GpuFlatLoads)) != 0 &&
		          !Thin::CanServeBoundDraw(copy),
		      "bound draw classifies GPU flat loads and refuses");
	}
	reject([](auto& f) { f.image_tables = true; }, "image tables");
	{
		auto copy       = eligible;
		copy.image_heap = true;
		Check(Thin::CanServeBoundDraw(copy), "bound draw accepts image heap");
	}
	reject([](auto& f) { f.lds_storage = true; }, "LDS storage");
	reject([](auto& f) { f.gds = true; }, "GDS");
	reject([](auto& f) { f.ray_tracing = true; }, "ray tracing");
	reject([](auto& f) { f.write_targets = true; }, "write targets");
	reject([](auto& f) { f.uniform_fill = true; }, "uniform fill");
	reject([](auto& f) { f.consumed_on_cpu = true; }, "CPU consumed");
	reject([](auto& f) { f.ordered_append = true; }, "ordered append");
	reject([](auto& f) { f.checked = true; }, "checks");
	reject([](auto& f) { f.descriptor_mask |= uint64_t {1} << static_cast<uint32_t>(BindingKind::SharedMemory); },
	       "shared memory descriptor");

	auto push_prog = Program({.base = 0, .registers = {0, 1}, .buffers = 1, .extra = 4, .start = IR::PushData::VertexWindow});
	std::vector<uint32_t> push_words(push_prog.bindings.ShaderDataDwords(), 0x55u);
	Thin::BoundDrawStagePush stage_push;
	Check(Thin::MakeBoundDrawStagePush(push_prog, push_words, stage_push) && !stage_push.uses_shader_data_buffer &&
	          stage_push.start == IR::PushData::DrawDwordCount && stage_push.clip_plane_dwords == 4u &&
	          stage_push.clip_plane_dword == push_prog.bindings.ClipPlaneDword(),
	      "bound draw stage push accepts push data with clip planes");

	auto draw_word_prog = Program({.base = 0, .registers = {0, 1}, .buffers = 1, .extra = 2, .start = IR::PushData::VertexWindow});
	draw_word_prog.bindings.draw_word_count = 3u;
	std::vector<uint32_t> draw_word_data(draw_word_prog.bindings.ShaderDataDwords(), 0x66u);
	Check(Thin::MakeBoundDrawStagePush(draw_word_prog, draw_word_data, stage_push) &&
	          stage_push.draw_word_count == 3u && stage_push.draw_word_dword == draw_word_prog.bindings.DrawWordDword(),
	      "bound draw stage push tracks draw words");

	auto buf_prog = Program({.base = 0, .registers = {0, 1}, .buffers = 1, .extra = 2});
	buf_prog.bindings.descriptor_mask |= uint64_t {1} << static_cast<uint32_t>(BindingKind::ShaderData);
	buf_prog.bindings.push_data_start_dword = IR::PushData::NoStart;
	std::vector<uint32_t> buf_words(buf_prog.bindings.ShaderDataDwords(), 0x77u);
	Check(Thin::MakeBoundDrawStagePush(buf_prog, buf_words, stage_push) && stage_push.uses_shader_data_buffer &&
	          stage_push.clip_plane_dwords == 2u && stage_push.shader_data == buf_words,
	      "bound draw stage push accepts ShaderData buffer with clip planes");

	const auto bad_ray_draw = Program({.base = 0, .registers = {0}, .ray_query = true});
	std::vector<uint32_t> ray_words_draw(bad_ray_draw.bindings.ShaderDataDwords(), 0u);
	Check(!Thin::MakeBoundDrawStagePush(bad_ray_draw, ray_words_draw, stage_push),
	      "bound draw stage push rejects ray query");

	auto thread_buf_prog = Program({.base = 0, .registers = {0, 1}, .threads = true, .buffers = 1});
	thread_buf_prog.bindings.descriptor_mask |= uint64_t {1} << static_cast<uint32_t>(BindingKind::ShaderData);
	thread_buf_prog.bindings.push_data_start_dword = IR::PushData::NoStart;
	std::vector<uint32_t> thread_buf_words(thread_buf_prog.bindings.ShaderDataDwords(), 0x33u);
	Check(Thin::MakeBoundDrawStagePush(thread_buf_prog, thread_buf_words, stage_push) &&
	          stage_push.uses_shader_data_buffer &&
	          stage_push.dispatch_thread == thread_buf_prog.bindings.dispatch_thread_dword,
	      "bound stage push tracks dispatch thread dword for ShaderData buffer");

	const auto rbase =
	    Thin::MakeResolvedDrawKey(0x9999, 0x1111, 0x2222, 0x3333, 4, true, 4, false, draw_state, true);
	Check(rbase == Thin::MakeResolvedDrawKey(0x9999, 0x1111, 0x2222, 0x3333, 4, true, 4, false, draw_state, true),
	      "resolved draw key is deterministic");
	Check(Thin::ResolvedDrawKeyHash {}(rbase) ==
	          Thin::ResolvedDrawKeyHash {}(
	              Thin::MakeResolvedDrawKey(0x9999, 0x1111, 0x2222, 0x3333, 4, true, 4, false, draw_state, true)),
	      "resolved draw key hash is deterministic");
	Check(!(rbase == Thin::MakeResolvedDrawKey(0x9998, 0x1111, 0x2222, 0x3333, 4, true, 4, false, draw_state, true)),
	      "resolved draw key tracks resource key");
	Check(!(rbase == Thin::MakeResolvedDrawKey(0x9999, 0x1112, 0x2222, 0x3333, 4, true, 4, false, draw_state, true)),
	      "resolved draw key tracks context key");
	Check(!(rbase == Thin::MakeResolvedDrawKey(0x9999, 0x1111, 0x2223, 0x3333, 4, true, 4, false, draw_state, true)),
	      "resolved draw key tracks user config key");
	Check(!(rbase == Thin::MakeResolvedDrawKey(0x9999, 0x1111, 0x2222, 0x3334, 4, true, 4, false, draw_state, true)),
	      "resolved draw key tracks vertex layout hash");
	Check(!(rbase == Thin::MakeResolvedDrawKey(0x9999, 0x1111, 0x2222, 0x3333, 4, true, 4, false, draw_state, false)),
	      "resolved draw key tracks PS presence");
	Check(!(rbase == Thin::MakeResolvedDrawKey(0x9999, 0x1111, 0x2222, 0x3333, 4, true, 2, false, indirect_arg, true)),
	      "resolved draw key tracks draw flags");
	Check(!(rbase == Thin::MakeResolvedDrawKey(0x9999, 0x1111, 0x2222, 0x3333, 4, true, 4, false, draw_state, true,
	                                           true, {.vertex = 5, .instance = 6})),
	      "resolved draw key tracks indirect draw and offsets");
}

void DrawUserConfigKeyPadding() {
	alignas(HW::UserConfig) unsigned char raw_a[sizeof(HW::UserConfig)];
	alignas(HW::UserConfig) unsigned char raw_b[sizeof(HW::UserConfig)];
	std::memset(raw_a, 0xaa, sizeof(raw_a));
	std::memset(raw_b, 0x55, sizeof(raw_b));
	auto* a = new (raw_a) HW::UserConfig();
	auto* b = new (raw_b) HW::UserConfig();
	a->SetPrimitiveType(Prospero::PrimitiveType::kTriList);
	b->SetPrimitiveType(Prospero::PrimitiveType::kTriList);
	a->SetPrimitiveResetControl(1u);
	b->SetPrimitiveResetControl(1u);
	a->SetGeControl({.primitive_group_size = 128u, .vertex_group_size = 256u});
	b->SetGeControl({.primitive_group_size = 128u, .vertex_group_size = 256u});
	a->SetGeUserVgprEn({.vgpr1 = true, .vgpr2 = false, .vgpr3 = true});
	b->SetGeUserVgprEn({.vgpr1 = true, .vgpr2 = false, .vgpr3 = true});
	a->SetIndexOffset(0u);
	b->SetIndexOffset(0xfffffffdu);
	a->SetObjectId(1u);
	b->SetObjectId(99u);
	const uint64_t key_a = DrawUserConfigKey(*a);
	const uint64_t key_b = DrawUserConfigKey(*b);
	Check(key_a == key_b, "DrawUserConfigKey ignores padding bytes, index offset, and object id");

	b->SetPrimitiveType(Prospero::PrimitiveType::kLineList);
	Check(DrawUserConfigKey(*b) != key_a, "DrawUserConfigKey tracks primitive type");
	b->SetPrimitiveType(Prospero::PrimitiveType::kTriList);

	b->SetPrimitiveResetControl(2u);
	Check(DrawUserConfigKey(*b) != key_a, "DrawUserConfigKey tracks primitive reset control");
	b->SetPrimitiveResetControl(1u);

	b->SetGeControl({.primitive_group_size = 64u, .vertex_group_size = 256u});
	Check(DrawUserConfigKey(*b) != key_a, "DrawUserConfigKey tracks ge control");
	b->SetGeControl({.primitive_group_size = 128u, .vertex_group_size = 256u});

	b->SetGeUserVgprEn({.vgpr1 = true, .vgpr2 = true, .vgpr3 = true});
	Check(DrawUserConfigKey(*b) != key_a, "DrawUserConfigKey tracks ge user vgpr enable");
	a->~UserConfig();
	b->~UserConfig();
}

void DepthAttachmentLayouts() {
	const vk::ImageAspectFlags d  = vk::ImageAspectFlagBits::eDepth;
	const vk::ImageAspectFlags s  = vk::ImageAspectFlagBits::eStencil;
	const vk::ImageAspectFlags ds = d | s;

	Check(DepthWritableAspects(vk::ImageLayout::eDepthStencilAttachmentOptimal) == ds, "writable ds");
	Check(DepthWritableAspects(vk::ImageLayout::eDepthAttachmentOptimal) == d, "writable d");
	Check(DepthWritableAspects(vk::ImageLayout::eDepthAttachmentStencilReadOnlyOptimal) == d, "writable d+sro");
	Check(DepthWritableAspects(vk::ImageLayout::eStencilAttachmentOptimal) == s, "writable s");
	Check(DepthWritableAspects(vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal) == s, "writable dro+s");
	Check(!DepthWritableAspects(vk::ImageLayout::eDepthStencilReadOnlyOptimal), "writable dsro empty");
	Check(!DepthWritableAspects(vk::ImageLayout::eGeneral), "writable general empty");

	Check(DepthAttachmentLayoutPermits(vk::ImageLayout::eDepthStencilAttachmentOptimal, ds, {}), "ds permits ds write");
	Check(DepthAttachmentLayoutPermits(vk::ImageLayout::eDepthStencilAttachmentOptimal, {}, {}), "ds permits read-only draw");
	Check(!DepthAttachmentLayoutPermits(vk::ImageLayout::eDepthStencilAttachmentOptimal, {}, d), "ds rejects sampled d");
	Check(DepthAttachmentLayoutPermits(vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal, s, d), "dro+s permits s write and d sample");
	Check(!DepthAttachmentLayoutPermits(vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal, d, d), "dro+s rejects d feedback");
	Check(DepthAttachmentLayoutPermits(vk::ImageLayout::eDepthAttachmentStencilReadOnlyOptimal, d, s), "d+sro permits d write and s sample");
	Check(DepthAttachmentLayoutPermits(vk::ImageLayout::eDepthStencilReadOnlyOptimal, {}, ds), "dsro permits ds sample");
	Check(!DepthAttachmentLayoutPermits(vk::ImageLayout::eDepthStencilReadOnlyOptimal, d, {}), "dsro rejects d write");
	Check(!DepthAttachmentLayoutPermits(vk::ImageLayout::eGeneral, d, d), "general left to feedback handler");

	Check(depth_attachment_layout(d, {}, {}) == vk::ImageLayout::eDepthAttachmentOptimal, "d unsampled stays writable");
	Check(depth_attachment_layout(d, {}, d) == vk::ImageLayout::eDepthReadOnlyOptimal, "d sampled is read-only");
	Check(depth_attachment_layout(s, {}, {}) == vk::ImageLayout::eStencilAttachmentOptimal, "s unsampled stays writable");
	Check(depth_attachment_layout(s, {}, s) == vk::ImageLayout::eStencilReadOnlyOptimal, "s sampled is read-only");
	Check(depth_attachment_layout(ds, {}, {}) == vk::ImageLayout::eDepthStencilAttachmentOptimal, "ds unsampled stays writable");
	Check(depth_attachment_layout(ds, d, {}) == vk::ImageLayout::eDepthStencilAttachmentOptimal, "ds d-only unsampled stays ds writable");
	Check(depth_attachment_layout(ds, s, d) == vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal, "ds s-write d-sample");
	Check(depth_attachment_layout(ds, d, s) == vk::ImageLayout::eDepthAttachmentStencilReadOnlyOptimal, "ds d-write s-sample");
	Check(depth_attachment_layout(ds, {}, d) == vk::ImageLayout::eDepthStencilReadOnlyOptimal, "ds no-write d-sample");
	Check(depth_attachment_layout(ds, d, d) == vk::ImageLayout::eDepthStencilReadOnlyOptimal, "ds feedback drops sampled write");
}

void ThinHintsAndStaleTessStateKey() {
	Thin::HintTable<64> hints;
	const auto          direct   = Thin::DispatchHintTag(0x100000ull, 0u, false, false);
	const auto          indirect = Thin::DispatchHintTag(0x100000ull, 0u, false, true);
	const auto          async    = Thin::DispatchHintTag(0x100000ull, 0u, true, false);
	Check(direct != indirect && direct != async, "dispatch hint tag distinguishes indirect and async");
	Check(!hints.Likely(direct), "fresh hint table does not predict likely");
	hints.Note(direct, false);
	Check(!hints.Likely(direct), "miss on empty slot does not enable hint");
	hints.Note(direct, true);
	Check(hints.Likely(direct), "first hit reaches threshold");
	hints.Note(direct, false);
	Check(!hints.Likely(direct), "single miss after initial hit drops below threshold");
	for (int i = 0; i < 30; ++i) {
		hints.Note(direct, true);
	}
	Check(hints.Likely(direct), "repeated hits saturate confidence");
	hints.Note(direct, false);
	Check(hints.Likely(direct), "saturated hint survives an occasional miss");
	for (int i = 0; i < 4; ++i) {
		hints.Note(direct, false);
	}
	Check(!hints.Likely(direct), "repeated misses disable hint");

	HW::Shader            sh_a {}, sh_b {};
	ShaderVertexInputInfo vi {};
	sh_a.SetEsShaderBase(0x200000ull);
	sh_b.SetEsShaderBase(0x200000ull);
	sh_a.SetPsShaderBase(0x300000ull);
	sh_b.SetPsShaderBase(0x300000ull);
	sh_b.SetLsShaderBase(0x400000ull);
	sh_b.SetHsShaderBase(0x500000ull);
	Check(DrawStateKey(1u, 2u, 3u, sh_a, vi) == DrawStateKey(1u, 2u, 3u, sh_b, vi),
	      "DrawStateKey ignores stale LS/HS registers on non-tessellated draws");
	vi.tess.input_control_points = 3u;
	Check(DrawStateKey(1u, 2u, 3u, sh_a, vi) != DrawStateKey(1u, 2u, 3u, sh_b, vi),
	      "DrawStateKey tracks LS/HS registers on tessellated draws");
}

}

int main() {
	Keys();
	Classification();
	Description();
	PushPacking();
	Table();
	Counting();
	BoundDispatch();
	BoundDraw();
	DrawUserConfigKeyPadding();
	DepthAttachmentLayouts();
	ThinHintsAndStaleTessStateKey();
	if (g_failures != 0) {
		std::fprintf(stderr, "%s: %u of %u checks FAILED\n", Name, g_failures, g_checks);
		return 1;
	}
	std::printf("%s: ok (%u checks)\n", Name, g_checks);
	return 0;
}
