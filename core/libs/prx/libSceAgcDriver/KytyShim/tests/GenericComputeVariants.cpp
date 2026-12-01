#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/pipelineInputAudit.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shaderCompiler.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace {

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;
namespace IR         = Recompiler::IR;

constexpr std::array<uint32_t, 31> LoopWords {
    0xf4080600u, 0xfa000100u, 0x7e080d00u, 0x060808f0u, 0x100808ffu, 0x3c800000u, 0x7e0a02f0u, 0x340c0084u,
    0x7e100280u, 0x7e120280u, 0x7e140280u, 0x7e160280u, 0xbe830380u, 0xbf0a0203u, 0xbf84000du, 0x8f248503u,
    0xf40c0200u, 0x48000000u, 0xbf8cc07fu, 0xf09c0f08u, 0x00c20004u, 0xbf8c3f70u, 0x3a100108u, 0x3a120309u,
    0x3a14050au, 0x3a16070bu, 0x80038103u, 0xbf82fff1u, 0xe0781000u, 0x80010806u, 0xbf810000u,
};

constexpr uint64_t GuestRegion   = 0x200800000ull;
constexpr size_t   GuestBytes    = 0x40000u;
constexpr uint64_t TableAddress  = 0x200810000ull;
constexpr uint64_t TextureA      = 0x200820000ull;
constexpr uint64_t TextureB      = 0x200820100ull;
constexpr uint64_t TextureC      = 0x200820200ull;
constexpr uint64_t OutputAddress = 0x200830000ull;
constexpr uint32_t Format8888    = 56;
constexpr uint32_t Format32UInt  = 20;

int       g_failures = 0;
uint32_t* g_guest    = nullptr;

void Check(bool condition, const std::string& what) {
	if (condition) return;
	std::fprintf(stderr, "FAILED: %s\n", what.c_str());
	g_failures++;
}

void CheckComputeQueueKeys() {
	ShaderInit();
	std::array<uint32_t, 2> code {0u, 0xbf810000u};
	HW::ComputeShaderInfo regs {};
	regs.cs_regs.data_addr = reinterpret_cast<uintptr_t>(code.data());
	const auto key = [&](bool async, bool indirect) {
		ShaderComputeInputInfo input {};
		input.async_compute = async;
		input.dispatch_indirect_threads = indirect;
		PrepareProgram(regs, input);
		std::vector<uint32_t> words;
		BuildStageStaticKey(input, words);
		return words;
	};
	for (const auto instruction: {0xbf800000u, 0xb9031818u, 0xb9070a18u, 0xbe802102u}) {
		code[0] = instruction;
		ShaderMapUserData(regs.cs_regs.data_addr, {.type = Prospero::ShaderBinaryType::kCs,
		                                          .code_size_bytes = sizeof(code)});
		Check(key(false, false) == key(true, false), "the compute queue stays out of the program key");
		Check(key(false, false) != key(false, true), "indirect dispatch keeps its own program key");
	}
}

using Texture = std::array<uint32_t, 8>;

Texture MakeTexture(uint64_t address, uint32_t format) {
	const auto base = address >> 8u;
	return {static_cast<uint32_t>(base), static_cast<uint32_t>((base >> 32u) & 0xffu) | (format << 20u) | (3u << 30u),
	        15u, 0xfacu | (9u << 28u), 0u, 0u, 0u, 0u};
}

bool MapGuest() {
#if defined(_WIN32)
	g_guest = static_cast<uint32_t*>(VirtualAlloc(reinterpret_cast<void*>(GuestRegion), GuestBytes,
	                                              MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
	void* mapped = mmap(reinterpret_cast<void*>(GuestRegion), GuestBytes, PROT_READ | PROT_WRITE,
	                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
	g_guest      = mapped == MAP_FAILED ? nullptr : static_cast<uint32_t*>(mapped);
#endif
	return g_guest == reinterpret_cast<uint32_t*>(GuestRegion);
}

void Poke(uint64_t address, uint32_t value) {
	g_guest[(address - GuestRegion) / 4u] = value;
}

bool ReadMemory(void*, uint64_t address, std::span<uint32_t> values) {
	for (size_t index = 0; index < values.size(); ++index) {
		const auto at = address + index * 4u;
		values[index] = at >= GuestRegion && at + 4u <= GuestRegion + GuestBytes ? g_guest[(at - GuestRegion) / 4u] : 0u;
	}
	return true;
}

struct Plan {
	ShaderComputeInputInfo info {};
	IR::ResourcePlan       plan;
};

Plan Translate() {
	Plan result;
	auto& info              = result.info;
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> user_data(16, 0u);
	const std::vector<uint32_t> code(LoopWords.begin(), LoopWords.end());
	Recompiler::CompileOptions  options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x9e1u;
	options.dump_ir            = false;
	options.user_data          = user_data;
	options.input_info.compute = &info;
	const auto source          = Recompiler::PrepareShaderSource(code, options);
	auto       translated      = Recompiler::TranslateProgram(source.decoded, options);
	result.plan                = IR::ExtractResourcePlan(translated.program);
	return result;
}

struct Materialized {
	bool                       ok = false;
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
};

Materialized Materialize(const IR::ResourcePlan& plan, const std::vector<Texture>& table,
                         uint32_t stride = 0, uint32_t bounds = 3, std::array<uint32_t, 16>* kept = nullptr) {
	std::fill_n(g_guest, GuestBytes / 4u, 0u);
	for (uint32_t entry = 0; entry < table.size(); ++entry) {
		for (uint32_t word = 0; word < 8u; ++word) Poke(TableAddress + entry * 32u + word * 4u, table[entry][word]);
	}
	const std::array<uint32_t, 4> sampler {0x12u, 0u, 0u, 0u};
	for (uint32_t word = 0; word < 4u; ++word) Poke(TableAddress + 0x100u + word * 4u, sampler[word]);
	std::array<uint32_t, 16> user_data {};
	user_data[0] = static_cast<uint32_t>(TableAddress);
	user_data[1] = static_cast<uint32_t>(TableAddress >> 32u);
	user_data[2] = static_cast<uint32_t>(table.size());
	user_data[4] = static_cast<uint32_t>(OutputAddress);
	user_data[5] = static_cast<uint32_t>(OutputAddress >> 32u) | (stride << 16u);
	user_data[6] = stride ? 64u : 64u * 16u;
	user_data[7] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (bounds << 28u);
	const IR::SrtRuntime runtime {.user_data = user_data, .read_specialization_memory = ReadMemory};
	Materialized         result;
	result.ok = IR::MaterializeResources(plan, runtime, result.snapshot, result.specialization);
	if (kept != nullptr) *kept = user_data;
	return result;
}

void LazyReadiness(const IR::ResourcePlan& plan, const IR::ResourceSpecialization& floats,
                   const IR::ResourceSpecialization& widened, const Texture& a, const Texture& c, bool on) {
	std::array<uint32_t, 16> user_data {};
	const auto live = Materialize(plan, {a, c}, 0, 3, &user_data);
	if (!live.ok) return;
	const IR::SrtRuntime runtime {.user_data = user_data, .read_specialization_memory = ReadMemory};
	const auto           start = IR::PushData::StartFor(0u, 0u);
	const std::array<IR::ComputeModuleState, 2> modules {{{.specialization = &floats, .push_start = start},
	                                                       {.specialization = &widened, .push_start = start}}};
	std::array<int, 2> asked {};
	bool               ready = true;
	const IR::ComputeModuleProbe probe {.built          = [](size_t) { return true; },
	                                    .pipeline_ready = [&](size_t index) {
		                                    ++asked[index];
		                                    return ready;
	                                    }};
	auto resources = live.snapshot;
	auto choice = IR::ServeComputeDispatch(plan, modules, SIZE_MAX, SIZE_MAX, false, resources, live.specialization,
	                                       runtime, 0u, &probe);
	Check(choice.index == (on ? 1u : SIZE_MAX), "the widened module serves the Uint dispatch");
	Check(asked[0] == 0, "a module that cannot hold the dispatch is never asked whether its pipeline is ready");
	Check(asked[1] == (on ? 1 : 0), "the module that holds the dispatch is asked once");
	ready     = false;
	asked     = {};
	resources = live.snapshot;
	choice = IR::ServeComputeDispatch(plan, modules, SIZE_MAX, SIZE_MAX, false, resources, live.specialization, runtime,
	                                  0u, &probe);
	Check(choice.index == SIZE_MAX, "a module still compiling does not serve");
	Check(asked[0] == 0 && asked[1] == (on ? 1 : 0), "a module still compiling is asked once per dispatch");
}

uint32_t ChildFor(const IR::ResourceSpecialization& specialization, const IR::ResourceSnapshot& snapshot,
                  uint32_t key) {
	const auto& root    = specialization.images[0];
	const auto  offset  = root.indirect_mapping_offset;
	const auto  count   = snapshot.flattened_srt[offset];
	for (uint32_t entry = 0; entry < count; ++entry) {
		if (snapshot.flattened_srt[offset + 1u + entry * 2u] != key) continue;
		const auto ordinal = snapshot.flattened_srt[offset + 2u + entry * 2u];
		if (ordinal == 0u) return 0u;
		uint32_t seen = 0;
		for (uint32_t index = 1; index < specialization.images.size(); ++index) {
			if (specialization.images[index].indirect_root == 0u && ++seen == ordinal) return index;
		}
		return UINT32_MAX;
	}
	return 0u;
}

bool SameTexture(const IR::DescriptorValue& value, const Texture& texture) {
	return std::equal(texture.begin(), texture.end(), value.dwords.begin());
}

void ReadyModuleGuards(const IR::ResourcePlan& plan, const IR::ResourceSpecialization& widened,
                       const Texture& a, const Texture& c) {
	std::array<uint32_t, 16> user_data {};
	const auto live = Materialize(plan, {a, c}, 0, 3, &user_data);
	Check(live.ok, "the guarded dispatch materializes");
	if (!live.ok) return;
	const IR::SrtRuntime runtime {.user_data = user_data, .read_specialization_memory = ReadMemory};
	constexpr uint32_t cursor = 4u;
	const auto start = IR::PushData::StartFor(cursor, 0u);
	std::array<IR::ComputeModuleState, 1> modules {{{.specialization = &widened, .push_start = start}}};
	int ready_queries = 0;
	const IR::ComputeModuleProbe probe {.built = [&](size_t index) { return modules[index].built; },
	                                    .pipeline_ready = [&](size_t index) {
		                                    ++ready_queries;
		                                    return modules[index].pipeline_ready;
	                                    }};
	const auto serve = [&](bool calls = false) {
		auto resources = live.snapshot;
		ready_queries = 0;
		const auto choice = IR::ServeComputeDispatch(plan, modules, SIZE_MAX, SIZE_MAX, calls, resources,
		                                             live.specialization, runtime, cursor, &probe);
		if (choice.index != SIZE_MAX) {
			const auto child = ChildFor(widened, resources, 1u);
			Check(child != 0u && child < resources.images.size() && SameTexture(resources.images[child], c),
			      "ready reuse binds the Uint descriptor to the widened module's slot");
		}
		return choice.index;
	};
	Check(serve() == 0u && ready_queries == 1, "an absent exact variant reuses the ready compatible module");
	modules[0].built = false;
	Check(serve() == SIZE_MAX && ready_queries == 0, "an unbuilt module is rejected before pipeline lookup");
	modules[0].built = true;
	modules[0].push_start = start + 1u;
	Check(serve() == SIZE_MAX && ready_queries == 0, "a wrong push layout is rejected before pipeline lookup");
	modules[0].push_start = start;
	modules[0].shared = true;
	Check(serve() == SIZE_MAX && ready_queries == 0, "a shared module is excluded from compatible reuse");
	modules[0].shared = false;
	modules[0].pipeline_ready = false;
	Check(serve() == SIZE_MAX && ready_queries == 1, "an unfinished pipeline is queried only once per dispatch");
	modules[0].pipeline_ready = true;
	Check(serve(true) == SIZE_MAX && ready_queries == 0, "a shader with calls cannot use compatible reuse");
	Check(serve() == 0u && ready_queries == 1, "rejected dispatches do not poison a later ready reuse");
}

struct TestImageHeap final: IR::ImageHeapSource {
	std::array<IR::DescriptorValue, 1> kinds;
	std::vector<uint32_t> rebound_mapping;
	bool allow_direct = false;
	bool allow_rebind = true;

	bool Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& result) override {
		if (!allow_direct || !request.table || request.count != 3u) return false;
		result = {.slots = TableAddress, .slot_count = 17, .kinds = kinds};
		return true;
	}

	bool AcquireList(const IR::ImageHeapList& request, IR::ImageHeapView& result) override {
		if (!allow_rebind || request.table == nullptr) return false;
		rebound_mapping = request.table->mapping;
		result = {.slots = TableAddress, .slot_count = 17, .kinds = kinds};
		return true;
	}
};

void CheckImageTableLifetime(IR::ResourcePlan& plan, IR::SrtRuntime runtime) {
	std::vector<size_t> reads;
	runtime.userdata = &reads;
	runtime.read_specialization_memory = [](void* userdata, uint64_t address, std::span<uint32_t> words) {
		if (address == TableAddress) static_cast<std::vector<size_t>*>(userdata)->push_back(words.size());
		return ReadMemory(nullptr, address, words);
	};

	IR::ResourceSpecialization specialization;
	IR::ResourceSnapshot snapshot;
	const auto capture = [&] {
		reads.clear();
		const bool ok = IR::MaterializeResources(plan, runtime, snapshot, specialization);
		Check(ok && snapshot.image_tables.size() == 1, "capture materializes one image table");
		Check(reads == std::vector<size_t>{24}, "capture reads all three descriptors including their upper words");
		return ok && snapshot.image_tables.size() == 1;
	};

	plan.info.images[0].r128 = true;
	if (!capture()) return;
	auto retained = snapshot;
	const std::weak_ptr<const IR::ImageTableSnapshot> observed = retained.image_tables.front();
	const auto& first = *retained.image_tables.front();
	const auto initial_id = first.slots_id;
	const auto original = first.raw[7];
	const auto old_mapping = first.mapping;
	const auto old_slots = first.slots;
	if (!capture()) return;
	Check(snapshot.image_tables.front() == retained.image_tables.front(), "unchanged table reuses the previous snapshot");
	snapshot = {};
	if (!capture()) return;
	Check(snapshot.image_tables.front() == retained.image_tables.front(), "cache hit shares the retained image table");
	{
		auto unavailable = runtime;
		unavailable.read_specialization_memory = [](void*, uint64_t address, std::span<uint32_t> words) {
			return address != TableAddress && ReadMemory(nullptr, address, words);
		};
		auto previous = snapshot;
		IR::ResourceSpecialization unused;
		Check(!IR::MaterializeResources(plan, unavailable, previous, unused),
		      "a cached table cannot hide a rejected guest read");
	}
	for (uint32_t change = 1; change <= 8; ++change) {
		Poke(TableAddress + 7u * 4u, original ^ change);
		if (!capture()) return;
		const auto& current = *snapshot.image_tables.front();
		Check(current.slots_id != initial_id && current.raw[7] == (original ^ change),
		      "a mutation of an unused R128 word produces a fresh capture");
		Check(current.mapping == old_mapping && current.slots == old_slots,
		      "an unused R128 word preserves slots and entry order");
	}
	Check(first.raw[7] == original && first.mapping == old_mapping && first.slots == old_slots,
	      "the retained snapshot survives mutation and cache eviction");
	retained = {};
	Check(observed.expired(), "evicted table is released with its last snapshot");
	Poke(TableAddress + 7u * 4u, original);
}

void CheckImageTableWidths(IR::ResourcePlan& plan, const IR::SrtRuntime& runtime, TestImageHeap& heap, bool on) {
	const auto original = plan.info.images.front();
	const auto base = MakeTexture(TextureA, Format8888);
	auto short_only = base;
	short_only[4] = 0xe0000000u;
	auto both = base;
	both[7] = 0x1234u;
	auto long_only = MakeTexture(TextureB, Format8888);
	long_only[3] = (long_only[3] & 0x0fffffffu) | (static_cast<uint32_t>(Prospero::ImageType::kColor2DArray) << 28u);
	const std::array entries {short_only, both, long_only};
	for (size_t i = 0; i < entries.size(); ++i)
		for (size_t j = 0; j < entries[i].size(); ++j)
			Poke(TableAddress + i * 32u + j * 4u, entries[i][j]);

	const auto check = [&](const Materialized& output, uint32_t root, bool short_view) {
		if (!output.ok || root >= output.specialization.images.size()) return false;
		const auto& image = output.specialization.images[root];
		if (image.table >= output.snapshot.image_tables.size()) return false;
		const auto& table = *output.snapshot.image_tables[image.table];
		const std::vector<uint32_t> expected = short_view ? std::vector<uint32_t>{3,1,1,0} : std::vector<uint32_t>{3,0,1,2};
		const auto& banks = output.snapshot.graphics_image_banks;
		if (image.table_mapping_offset != IR::RuntimeTableMapping || root >= banks.size()) return false;
		const auto at = banks[root];
		return table.mapping == expected && table.slots.size() == (short_view ? 2u : 3u) &&
		       SameTexture(table.slots[1], short_view ? base : both) &&
		       (short_view || SameTexture(table.slots[2], long_only)) &&
		       table.raw.size() == 24 && table.raw[4] == short_only[4] && table.raw[15] == both[7] &&
		       at + expected.size() <= output.snapshot.flattened_srt.size() &&
		       std::equal(expected.begin(), expected.end(), output.snapshot.flattened_srt.begin() + at);
	};
	heap.allow_direct = false;
	heap.allow_rebind = true;
	for (const bool first_short : {true,false}) {
		Materialized first;
		auto& root = plan.info.images[0];
		root.r128 = first_short;
		first.ok = IR::MaterializeResources(plan, runtime, first.snapshot, first.specialization);
		Check(check(first, 0, first_short), "first width selects the proper image slots and words");
		root.r128 = !first_short;
		Materialized other;
		other.ok = IR::MaterializeResources(plan, runtime, other.snapshot, other.specialization);
		Check(check(other, 0, !first_short), "cross-call cache keeps the two widths distinct");
		heap.allow_direct = true;
		Materialized target;
		target.ok = IR::MaterializeResources(plan, runtime, target.snapshot, target.specialization);
		heap.allow_direct = false;
		IR::ResourceSnapshot aligned;
		heap.rebound_mapping.clear();
		if (on && first.ok && other.ok && target.ok) {
			Check(IR::RebindComputeImages(plan, runtime, other.snapshot, other.specialization, target.specialization, aligned) &&
			      !heap.rebound_mapping.empty(), "matching captured image table can bind to the heap");
			heap.rebound_mapping.clear();
			IR::RebindComputeImages(plan, runtime, first.snapshot, first.specialization, target.specialization, aligned);
			Check(heap.rebound_mapping.empty(), "captured image table with another width never reaches the heap");
		}
		first.ok = IR::MaterializeResources(plan, runtime, first.snapshot, first.specialization);
		Check(check(first, 0, !first_short), "previous snapshot cannot provide slots of another width");
	}

	CheckImageTableLifetime(plan, runtime);

	plan.info.images.push_back(original);
	for (const bool first_short : {true,false}) {
		plan.info.images[0].r128 = first_short;
		plan.info.images[1].r128 = !first_short;
		plan.info.images[1].skip_degamma = true;
		plan.info.images[1].paired_view = 0u;
		IR::CompileSrtWalker(plan);
		Materialized mixed;
		mixed.ok = IR::MaterializeResources(plan, runtime, mixed.snapshot, mixed.specialization);
		Check(check(mixed, 0, first_short) && check(mixed, 1, !first_short) && mixed.snapshot.image_tables.size() == 2,
		      "coexisting widths get distinct table mappings in either order");
	}
}

void CheckStoredLayout(IR::CompiledShaderInfo built, const char* what) {
	IR::Writer writer;
	IR::IoAll(writer, built);
	IR::Reader reader {writer.bytes};
	IR::CompiledShaderInfo restored;
	IR::IoAll(reader, restored);
	Check(!writer.failure.Failed() && reader.ok && reader.bytes.empty() && restored.bindings == built.bindings &&
	          restored.bindings.ShaderDataDwords() == built.bindings.ShaderDataDwords(),
	      std::string("a module read back from the shader store keeps the shader data layout of its ") + what);
}

void CheckTableBankLayout() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> user_data(16, 0u);
	const std::vector<uint32_t> code(LoopWords.begin(), LoopWords.end());
	Recompiler::CompileOptions  options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x9e2u;
	options.dump_ir            = false;
	options.user_data          = user_data;
	options.input_info.compute = &info;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	auto       plan       = IR::ExtractResourcePlan(translated.program);
	if (plan.info.images.size() != 1 || plan.info.buffers.empty() ||
	    !plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor) {
		Check(false, "the bank fixture has one image read through a descriptor table");
		return;
	}
	auto& indirect         = *plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
	indirect.table_source  = plan.info.buffers.front().source;
	indirect.table_array   = true;
	indirect.table_mask    = 0x7fu;
	indirect.table_offset  = 0;
	translated.program.descriptor_sources = plan.descriptor_sources;
	const auto a = MakeTexture(TextureA, Format8888);
	const auto b = MakeTexture(TextureB, Format8888);
	std::fill_n(g_guest, GuestBytes / 4u, 0u);
	for (uint32_t i = 0; i < a.size(); ++i) {
		Poke(TableAddress + i * 4u, a[i]);
		Poke(TableAddress + 32u + i * 4u, b[i]);
	}
	std::array<uint32_t, 16> user {};
	user[0] = user[4] = static_cast<uint32_t>(TableAddress);
	user[1] = user[5] = static_cast<uint32_t>(TableAddress >> 32u);
	user[2] = 3;
	user[6] = 96;
	user[7] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	TestImageHeap heap;
	const IR::SrtRuntime runtime {.user_data = user, .read_specialization_memory = ReadMemory, .image_heap = &heap};
	Materialized table;
	table.ok = IR::MaterializeResources(plan, runtime, table.snapshot, table.specialization);
	const auto& banks = table.snapshot.graphics_image_banks;
	Check(table.ok && table.specialization.images.size() == 1 && table.specialization.images[0].table_capacity != 0 &&
	          table.specialization.images[0].table_mapping_offset == IR::RuntimeTableMapping && banks.size() == 1,
	      "a table without a dense root reads its position at run time");
	if (!table.ok || banks.size() != 1 || table.snapshot.image_tables.size() != 1) return;
	const auto& map = table.snapshot.image_tables.front()->mapping;
	Check(banks[0] <= table.snapshot.flattened_srt.size() && map.size() <= table.snapshot.flattened_srt.size() - banks[0] &&
	          std::equal(map.begin(), map.end(), table.snapshot.flattened_srt.begin() + banks[0]),
	      "the table position points at the live table entries");
	auto compiled = Recompiler::CompileProgram(std::move(translated), options, table.specialization, 0);
	const auto& bindings = compiled.program.bindings;
	Check(!compiled.spirv.empty() && bindings.image_bank_count == banks.size(),
	      "the module reads exactly the table positions the dispatch writes");
	Check(bindings.image_bank_count == 0 ||
	          bindings.ImageBankDword() + bindings.image_bank_count <= bindings.ShaderDataDwords(),
	      "the table positions sit inside the shader data");
	CheckStoredLayout(std::move(compiled.program).TakeCompiledInfo(), "table positions");
}

void CheckRuntimeTableLayout() {
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> user_data(16, 0u);
	const std::vector<uint32_t> code(LoopWords.begin(), LoopWords.end());
	Recompiler::CompileOptions  options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x9e3u;
	options.dump_ir            = false;
	options.user_data          = user_data;
	options.input_info.compute = &info;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	auto       plan       = IR::ExtractResourcePlan(translated.program);
	if (plan.info.images.size() != 1 || plan.info.buffers.empty() ||
	    !plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor) {
		Check(false, "the run-time table fixture has one image read through a descriptor table");
		return;
	}
	auto& indirect        = *plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
	indirect.table_source = plan.info.buffers.front().source;
	indirect.table_array  = true;
	indirect.table_mask   = 0x7fu;
	indirect.table_offset = 0;
	translated.program.descriptor_sources = plan.descriptor_sources;
	const auto a = MakeTexture(TextureA, Format8888);
	const auto b = MakeTexture(TextureB, Format8888);
	std::fill_n(g_guest, GuestBytes / 4u, 0u);
	for (uint32_t i = 0; i < a.size(); ++i) {
		Poke(TableAddress + i * 4u, a[i]);
		Poke(TableAddress + 32u + i * 4u, b[i]);
	}
	std::array<uint32_t, 16> user {};
	user[0] = user[4] = static_cast<uint32_t>(TableAddress);
	user[1] = user[5] = static_cast<uint32_t>(TableAddress >> 32u);
	user[2] = 3;
	user[6] = 96;
	user[7] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	TestImageHeap heap;
	const IR::SrtRuntime runtime {.user_data = user, .read_specialization_memory = ReadMemory, .image_heap = &heap};
	Materialized table;
	table.ok = IR::MaterializeResources(plan, runtime, table.snapshot, table.specialization);
	if (!table.ok || table.specialization.images.size() != 1 || table.specialization.images[0].table_capacity == 0u) {
		Check(false, "the run-time table fixture materializes a table");
		return;
	}
	auto runtime_shape                     = table.specialization;
	runtime_shape.images[0].table_capacity = IR::RuntimeTableCapacity;
	auto compiled = Recompiler::CompileProgram(std::move(translated), options, runtime_shape, 0);
	const auto& bindings = compiled.program.bindings;
	const auto  kind     = IR::DescriptorBindingForImage(compiled.program.info.images.front());
	Check(!compiled.spirv.empty() && bindings.UsesRuntimeTables() && bindings.runtime_table_count == 1u &&
	          kind.has_value() &&
	          bindings.descriptor_counts[static_cast<size_t>(*kind)] == compiled.program.info.images.front().mip_count &&
	          bindings.RuntimeTableDword() + bindings.runtime_table_count <= bindings.ShaderDataDwords(),
	      "a run-time table adds no fixed descriptor to its root and one base word inside the shader data");
	std::vector<IR::RuntimeTableRange> ranges;
	const auto live = IR::RuntimeTableRanges(compiled.program.info.images, table.snapshot, ranges);
	Check(live == table.snapshot.image_tables.front()->slots.size() && ranges.size() == 1u && ranges[0].first &&
	          ranges[0].base == 0u && ranges[0].count == live,
	      "a run-time table binds exactly its live slots");
	CheckStoredLayout(std::move(compiled.program).TakeCompiledInfo(), "run-time tables");
}

void CheckStoredFormatLayout() {
	constexpr std::array<uint32_t, 7> words {0x34020082u, 0xe0001000u, 0x80000201u, 0xbf8c0000u,
	                                         0xe0701000u, 0x80010201u, 0xbf810000u};
	ShaderComputeInputInfo info {};
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	const std::vector<uint32_t> user_data(16, 0u);
	const std::vector<uint32_t> code(words.begin(), words.end());
	Recompiler::CompileOptions  options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x9e3u;
	options.dump_ir            = false;
	options.user_data          = user_data;
	options.input_info.compute = &info;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan       = IR::ExtractResourcePlan(translated.program);
	const auto sharp      = [](uint64_t address) {
		return std::array<uint32_t, 4> {static_cast<uint32_t>(address), static_cast<uint32_t>((address >> 32u) & 0xffffu),
		                                64u * 4u, 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u)};
	};
	std::array<uint32_t, 16> sharps {};
	const auto input  = sharp(TextureA);
	const auto output = sharp(OutputAddress);
	std::copy(input.begin(), input.end(), sharps.begin());
	std::copy(output.begin(), output.end(), sharps.begin() + 4);
	const IR::SrtRuntime       runtime {.user_data = sharps};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization specialization;
	const auto formatted = std::ranges::find_if(plan.info.buffers, &IR::BufferResource::formatted);
	Check(IR::MaterializeResources(plan, runtime, snapshot, specialization) && formatted != plan.info.buffers.end() &&
	          specialization.buffers.size() == plan.info.buffers.size(),
	      "the format fixture reads one formatted buffer");
	if (formatted == plan.info.buffers.end() || specialization.buffers.size() != plan.info.buffers.size()) return;
	specialization.buffers[static_cast<size_t>(formatted - plan.info.buffers.begin())].packed_stride |=
	    IR::RuntimeBufferFormat;
	auto compiled = Recompiler::CompileProgram(std::move(translated), options, specialization, 0);
	Check(!compiled.spirv.empty() && compiled.program.bindings.format_count != 0,
	      "a buffer format read at run time takes its place in the shader data");
	CheckStoredLayout(std::move(compiled.program).TakeCompiledInfo(), "buffer formats read at run time");
}

void RebindTableAndHeap(bool on) {
	auto fixture = Translate();
	auto& plan = fixture.plan;
	Check(plan.info.images.size() == 1 && !plan.info.buffers.empty(), "fixture has a source image and buffer");
	if (plan.info.images.size() != 1 || plan.info.buffers.empty()) return;
	auto& indirect = plan.descriptor_sources[plan.info.images.front().source].indirect_descriptor;
	Check(indirect.has_value(), "fixture has an indirect image source");
	if (!indirect) return;
	indirect->table_source = plan.info.buffers.front().source;
	indirect->table_array = true;
	indirect->table_mask = 0x7fu;
	indirect->table_offset = 0;

	const auto a = MakeTexture(TextureA, Format8888);
	const auto b = MakeTexture(TextureB, Format8888);
	std::fill_n(g_guest, GuestBytes / 4u, 0u);
	for (uint32_t i = 0; i < a.size(); ++i) {
		Poke(TableAddress + i * 4u, a[i]);
		Poke(TableAddress + 32u + i * 4u, b[i]);
	}
	std::array<uint32_t, 16> user {};
	user[0] = user[4] = static_cast<uint32_t>(TableAddress);
	user[1] = user[5] = static_cast<uint32_t>(TableAddress >> 32u);
	user[2] = 3;
	user[6] = 96;
	user[7] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	TestImageHeap heap;
	heap.kinds[0].dword_count = 8;
	std::copy(a.begin(), a.end(), heap.kinds[0].dwords.begin());
	const IR::SrtRuntime runtime {.user_data = user, .read_specialization_memory = ReadMemory, .image_heap = &heap};
	Materialized table;
	Materialized native_heap;
	table.ok = IR::MaterializeResources(plan, runtime, table.snapshot, table.specialization);
	heap.allow_direct = true;
	native_heap.ok = IR::MaterializeResources(plan, runtime, native_heap.snapshot, native_heap.specialization);
	Check(table.ok && native_heap.ok, "the fixture materializes both table and heap addressing");
	if (!table.ok || !native_heap.ok) return;
	Materialized fallback;
	fallback.ok = IR::MaterializeFallbackResources(plan, runtime, fallback.snapshot, fallback.specialization);
	auto dynamic_table = table.specialization;
	IR::ReadStridesAtRunTime(plan, dynamic_table);
	Check(table.specialization.images[0].table_mapping_offset == IR::RuntimeTableMapping &&
	          !table.snapshot.graphics_image_banks.empty(),
	      "the natural table reads its position at run time");
	if (table.snapshot.graphics_image_banks.empty()) return;
	auto widened_table = dynamic_table;
	widened_table.images[0].table_capacity *= 2u;
	Check(fallback.ok && fallback.specialization == widened_table &&
	          IR::AlignResources(plan, table.snapshot, table.specialization, fallback.specialization, nullptr) == on,
	      "a small fallback table keeps one capacity tier of room and still serves the table dispatch");
	{
		auto large = table.specialization;
		large.images[0].table_capacity = IR::MaxIndirectDescriptorProbes / 2u;
		const std::array<const IR::ResourceSpecialization*, 1> recorded {&large};
		Materialized ceiling;
		ceiling.ok = IR::MaterializeFallbackResources(plan, runtime, ceiling.snapshot, ceiling.specialization, recorded);
		Check(ceiling.ok && ceiling.specialization.images[0].table_capacity == IR::MaxIndirectDescriptorProbes,
		      "a fallback table whose recorded capacity reaches half the ceiling takes the ceiling");
		Check(IR::ComputeFallbackFirst(plan, table.specialization),
		      "a fallback needed for a table of descriptors is built before the natural variant");
	}
	{
		IR::SetRuntimeImageTableLimit(4096u);
		Materialized runtime_tables;
		runtime_tables.ok =
		    IR::MaterializeFallbackResources(plan, runtime, runtime_tables.snapshot, runtime_tables.specialization);
		auto expected                     = dynamic_table;
		expected.images[0].table_capacity = IR::RuntimeTableCapacity;
		Check(runtime_tables.ok && runtime_tables.specialization == expected,
		      "with run-time tables the fallback table keeps no capacity");
		auto big        = table;
		auto wide_table = *big.snapshot.image_tables[0];
		wide_table.slots.resize(60000u, wide_table.slots.back());
		big.snapshot.image_tables[0]              = std::make_shared<const IR::ImageTableSnapshot>(std::move(wide_table));
		big.specialization.images[0].table_capacity = 131072u;
		Check(!IR::AlignResources(plan, big.snapshot, big.specialization, expected, nullptr),
		      "a run-time table beyond the host's descriptor limit is refused");
		IR::SetRuntimeImageTableLimit(262144u);
		Check(IR::AlignResources(plan, big.snapshot, big.specialization, expected, nullptr) == on,
		      "a run-time table serves a table larger than any capacity tier of its fallback");
		auto huge        = big;
		auto huge_table  = *huge.snapshot.image_tables[0];
		huge_table.slots.resize(IR::MaxIndirectDescriptorProbes + 1u, huge_table.slots.back());
		huge.snapshot.image_tables[0] = std::make_shared<const IR::ImageTableSnapshot>(std::move(huge_table));
		Check(!IR::AlignResources(plan, huge.snapshot, huge.specialization, expected, nullptr),
		      "a run-time table refuses a table beyond the per-table ceiling");
		Check(!IR::AlignResources(plan, big.snapshot, big.specialization, fallback.specialization, nullptr),
		      "a fixed fallback table refuses a table larger than its capacity");
		auto images                     = plan.info.images;
		images[0].table                 = 0;
		images[0].table_capacity        = IR::RuntimeTableCapacity;
		images.push_back(images[0]);
		images.push_back(images[0]);
		images[2].skip_degamma = true;
		std::vector<IR::RuntimeTableRange> ranges;
		const auto live = IR::RuntimeTableRanges(images, big.snapshot, ranges);
		Check(live == 120000u && ranges.size() == 3u && ranges[0].first && !ranges[1].first && ranges[1].base == 0u &&
		          ranges[2].first && ranges[2].base == 60000u && ranges[2].count == 60000u,
		      "roots sharing a table and a view share their run-time range, another view gets its own");
		IR::SetRuntimeImageTableLimit(0u);
		Materialized fixed;
		fixed.ok = IR::MaterializeFallbackResources(plan, runtime, fixed.snapshot, fixed.specialization);
		Check(fixed.ok && fixed.specialization == fallback.specialization,
		      "without host support the fallback table keeps a fixed capacity");
	}
	{
		const std::array<const IR::ResourceSpecialization*, 2> known {&table.specialization, &fallback.specialization};
		Materialized again;
		again.ok = IR::MaterializeFallbackResources(plan, runtime, again.snapshot, again.specialization, known);
		Check(again.ok && again.specialization == fallback.specialization,
		      "a fallback rebuilt with the previous fallback among the known recipes keeps its capacity");
	}
	fallback.specialization.images[0].table_capacity = dynamic_table.images[0].table_capacity;
	Check(fallback.ok && fallback.specialization == dynamic_table &&
	          !fallback.snapshot.graphics_image_banks.empty() &&
	          fallback.snapshot.graphics_image_banks[0] == table.snapshot.graphics_image_banks[0] &&
	          fallback.snapshot.flattened_srt == table.snapshot.flattened_srt && fallback.snapshot.image_tables.size() == 1,
	      "a materialization that avoids the heap takes the table form while the heap accepts the view");
	auto shifted = table;
	shifted.snapshot.graphics_image_banks[0] += 4;
	shifted.snapshot.flattened_srt.insert(shifted.snapshot.flattened_srt.begin(), 4, 0);
	IR::ResourceSnapshot bound;
	Check(IR::AlignResources(plan, shifted.snapshot, shifted.specialization, dynamic_table, &bound) == on &&
	          (!on || (bound.graphics_image_banks.at(0) == shifted.snapshot.graphics_image_banks[0] &&
	                   bound.flattened_srt == shifted.snapshot.flattened_srt)),
	      "the prepared table binds the current mapping offset");
	Check(table.snapshot.image_tables.size() == 1 && native_heap.snapshot.image_tables.empty(),
	      "table and heap use distinct address representations");
	if (table.snapshot.image_tables.size() != 1 || !native_heap.snapshot.image_tables.empty()) return;
	Check(IR::CanRebindComputeImages(plan, table.specialization, native_heap.specialization) == on,
	      "ready heap shape can represent the same typed table");
	IR::ResourceSnapshot rebound;
	const bool to_heap = IR::RebindComputeImages(plan, runtime, table.snapshot, table.specialization,
	                                            native_heap.specialization, rebound);
	Check(to_heap == on, "table dispatch can rematerialize compatible heap bindings");
	if (to_heap) {
		Check(heap.rebound_mapping == std::vector<uint32_t> {3, 1, 2, 0},
		      "heap bridge preserves entry ordinals and the null slot");
		Check(rebound.flattened_srt == native_heap.snapshot.flattened_srt && rebound.images == native_heap.snapshot.images,
		      "heap bridge produces the same resource shape as normal heap materialization");
	}
	const bool to_table = IR::RebindComputeImages(plan, runtime, native_heap.snapshot, native_heap.specialization,
	                                             table.specialization, rebound);
	Check(to_table == on, "heap dispatch can rematerialize compatible table bindings");
	if (to_table) {
		Check(rebound.image_tables.size() == 1 && rebound.image_tables[0]->mapping == table.snapshot.image_tables[0]->mapping &&
		          rebound.flattened_srt == table.snapshot.flattened_srt,
		      "table bridge preserves original descriptor lookup");
	}
	auto dynamic_heap = native_heap.specialization;
	IR::ReadStridesAtRunTime(plan, dynamic_heap);
	auto& output = dynamic_heap.buffers.front();
	Check(IR::HasRuntimeStride(output.packed_stride), "the output buffer can read its live bounds");
	output.packed_stride ^= IR::ExactBufferBounds;
	Check(IR::RebindComputeImages(plan, runtime, table.snapshot, table.specialization, dynamic_heap, rebound) == on,
	      "a table dispatch can bind a ready heap with a different dynamic output bound");
	{
		auto degamma_table = table.specialization;
		degamma_table.images[0].skip_degamma = true;
		Check(!IR::CanRebindComputeImages(plan, table.specialization, degamma_table),
		      "table-to-table rebind still rejects differing degamma state");
		Check(IR::CanRebindComputeImages(plan, native_heap.specialization, degamma_table) == on &&
		          IR::CanRebindComputeImages(plan, degamma_table, native_heap.specialization) == on,
		      "heap-table conversion allows skip_degamma mismatch pending rematerialization");
		Check(IR::RebindComputeImages(plan, runtime, table.snapshot, degamma_table, native_heap.specialization, rebound) == on,
		      "table with skip_degamma rematerializes cleanly onto a heap target");
		Check(!IR::RebindComputeImages(plan, runtime, native_heap.snapshot, native_heap.specialization, degamma_table, rebound),
		      "heap-to-table rebind still rejects after rematerialize when live sampler does not skip degamma");
		auto&      paired_plan      = plan;
		const auto saved_paired     = paired_plan.info.images[0].paired_view;
		const auto saved_skip       = paired_plan.info.images[0].skip_degamma;
		paired_plan.info.images[0].paired_view  = 0u;
		paired_plan.info.images[0].skip_degamma = true;
		heap.allow_direct                       = false;
		Materialized paired_table;
		paired_table.ok = IR::MaterializeResources(paired_plan, runtime, paired_table.snapshot, paired_table.specialization);
		heap.allow_direct = true;
		Materialized paired_heap;
		paired_heap.ok = IR::MaterializeResources(paired_plan, runtime, paired_heap.snapshot, paired_heap.specialization);
		Check(paired_table.ok && paired_heap.ok && paired_table.specialization.images[0].skip_degamma &&
		          !paired_heap.specialization.images[0].skip_degamma,
		      "paired degamma plan sets skip_degamma on the table only");
		if (paired_table.ok && paired_heap.ok) {
			IR::ResourceSnapshot paired_rebound;
			Check(IR::RebindComputeImages(paired_plan, runtime, paired_heap.snapshot, paired_heap.specialization,
			                              paired_table.specialization, paired_rebound) == on &&
			          IR::RebindComputeImages(paired_plan, runtime, paired_table.snapshot, paired_table.specialization,
			                                  paired_heap.specialization, paired_rebound) == on,
			      "heap-table conversion succeeds in both directions when live sampler skips degamma");
		}
		paired_plan.info.images[0].paired_view  = saved_paired;
		paired_plan.info.images[0].skip_degamma = saved_skip;
		heap.allow_direct                       = true;
	}
	using Step = IR::ServeRefusal::Step;
	const auto refused = [&](Step step, uint32_t index = UINT32_MAX, bool after_rebind = false) {
		const auto refusal = IR::ClosestServeRefusal();
		IR::ClearServeRefusal();
		return !on || (refusal.step == step && refusal.index == index && refusal.rebound == after_rebind);
	};
	IR::ClearServeRefusal();
	auto invalid = native_heap.specialization;
	invalid.images.back().numeric_class = Prospero::TextureNumericClass::Uint;
	Check(!IR::CanRebindComputeImages(plan, table.specialization, invalid), "heap bridge rejects different child types");
	Check(refused(Step::HeapKinds, 0), "a heap with other child types is named as the refusal");
	invalid = table.specialization;
	invalid.images[0].table_entry_mask ^= 1u;
	Check(!IR::CanRebindComputeImages(plan, native_heap.specialization, invalid), "table bridge rejects different masks");
	Check(refused(Step::TableConversion, 0), "a table with another mask is named as the refusal");
	heap.allow_rebind = false;
	uint32_t table_reads = 0;
	auto refused_runtime = runtime;
	refused_runtime.userdata = &table_reads;
	refused_runtime.read_specialization_memory = [](void* data, uint64_t address, std::span<uint32_t> words) {
		if (address == TableAddress) ++*static_cast<uint32_t*>(data);
		return ReadMemory(nullptr, address, words);
	};
	Check(!IR::RebindComputeImages(plan, refused_runtime, table.snapshot, table.specialization, native_heap.specialization, rebound),
	      "heap allocation rejection never installs an incompatible snapshot");
	Check(table_reads == 0, "an unavailable heap candidate does not rebuild the local descriptor table");
	Check(refused(Step::HeapUnavailable, 0), "a failed heap acquisition names the root that needs a heap view");
	Check(!IR::AlignResources(plan, table.snapshot, table.specialization, native_heap.specialization, nullptr),
	      "a table dispatch does not align with a heap variant of another view count");
	Check(refused(Step::TableViewCount), "a table dispatch with another view count is named as the refusal");

	auto widened = table.specialization;
	widened.images[0].table_capacity *= 2;
	Check(IR::AlignResources(plan, table.snapshot, table.specialization, widened, nullptr) == on,
	      "an otherwise identical wider table accepts the existing slots");
	Check(IR::ClosestServeRefusal().step == (on ? Step::None : Step::ResourceCount), "a variant that serves names no refusal");
	IR::ClearServeRefusal();
	widened.images[0].table_capacity = 1;
	Check(!IR::AlignResources(plan, table.snapshot, table.specialization, widened, nullptr),
	      "an undersized table rejects the existing slots");
	Check(refused(Step::TableView, 0), "an undersized table is named as the refusal");
	CheckImageTableWidths(plan, runtime, heap, on);

	auto dense_fixture = Translate();
	auto& bounded_plan = dense_fixture.plan;
	auto& bounded_indirect = *bounded_plan.descriptor_sources[bounded_plan.info.images.front().source].indirect_descriptor;
	bounded_indirect.table_source = bounded_plan.info.buffers.front().source;
	bounded_indirect.table_scalar = true;
	bounded_indirect.table_array = false;
	bounded_indirect.table_maximum = 2u;
	bounded_indirect.table_stride = 32u;
	bounded_indirect.key_count = {};

	std::fill_n(g_guest, GuestBytes / 4u, 0u);
	for (uint32_t i = 0; i < a.size(); ++i) {
		Poke(TableAddress + i * 4u, a[i]);
		Poke(TableAddress + 32u + i * 4u, b[i]);
	}
	struct BoundedHeap final: IR::ImageHeapSource {
		std::array<IR::DescriptorValue, 1> kinds {};
		bool allow_direct = false;
		bool Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& result) override {
			if (!allow_direct || request.table || request.count == 0u) return false;
			result = {.slots = TableAddress, .slot_count = 17u, .kinds = kinds};
			return true;
		}
	} bounded_heap;
	bounded_heap.kinds[0].dword_count = 8u;
	std::copy(a.begin(), a.end(), bounded_heap.kinds[0].dwords.begin());
	const IR::SrtRuntime bounded_runtime {.user_data = user, .read_specialization_memory = ReadMemory, .image_heap = &bounded_heap};
	Materialized dense_shape;
	bounded_heap.allow_direct = false;
	dense_shape.ok = IR::MaterializeResources(bounded_plan, bounded_runtime, dense_shape.snapshot, dense_shape.specialization);
	Materialized heap_shape;
	bounded_heap.allow_direct = true;
	heap_shape.ok = IR::MaterializeResources(bounded_plan, bounded_runtime, heap_shape.snapshot, heap_shape.specialization);
	Check(dense_shape.ok && heap_shape.ok && dense_shape.specialization.images.size() >= 2u &&
	          !dense_shape.specialization.images[0].heap && heap_shape.specialization.images[0].heap,
	      "bounded table materializes both dense root and heap shapes");
	if (dense_shape.ok && heap_shape.ok) {
		Check(IR::CanRebindComputeImages(bounded_plan, dense_shape.specialization, heap_shape.specialization, &dense_shape.snapshot) == on,
		      "ready heap shape can serve compatible dense root slots");
		IR::ResourceSnapshot dense_rebound;
		Check(IR::RebindComputeImages(bounded_plan, bounded_runtime, dense_shape.snapshot, dense_shape.specialization,
		                              heap_shape.specialization, dense_rebound) == on,
		      "dense root dispatch can rematerialize onto a ready heap module");
		if (on) {
			Check(dense_rebound.flattened_srt == heap_shape.snapshot.flattened_srt &&
			          dense_rebound.images == heap_shape.snapshot.images,
			      "dense-to-heap bridge produces the same resource shape as normal heap materialization");
		}
		IR::ClearServeRefusal();
		auto uint_dense = dense_shape.specialization;
		uint_dense.images.back().numeric_class = Prospero::TextureNumericClass::Uint;
		Check(!IR::CanRebindComputeImages(bounded_plan, uint_dense, heap_shape.specialization),
		      "dense-to-heap bridge rejects missing child kinds");
		Check(refused(Step::HeapKinds, 0), "a missing dense child kind is named as HeapKinds");
		IR::ClearServeRefusal();
		bounded_heap.allow_direct = false;
		IR::ResourceSnapshot unavailable_rebound;
		Check(!IR::RebindComputeImages(bounded_plan, bounded_runtime, dense_shape.snapshot, dense_shape.specialization,
		                               heap_shape.specialization, unavailable_rebound),
		      "dense-to-heap bridge fails fast when heap acquisition fails");
		Check(refused(Step::HeapUnavailable, 0), "failed bounded heap acquisition is named as HeapUnavailable");
		bounded_heap.allow_direct = true;
	}
	{
		constexpr uint32_t OverflowSlots = 8193u;
		auto overflow_base = table.specialization;
		overflow_base.images[0].heap                 = false;
		overflow_base.images[0].table                = IR::ImageResource::NoImageTable;
		overflow_base.images[0].table_capacity       = 0u;
		overflow_base.images[0].table_mapping_offset = 0u;
		overflow_base.images[0].table_entry_mask     = 0u;
		overflow_base.images[0].indirect_root        = 0u;
		auto overflow_more = overflow_base;
		overflow_base.images.resize(1u + OverflowSlots - 1u, overflow_base.images[0]);
		overflow_more.images.resize(1u + OverflowSlots, overflow_more.images[0]);
		for (size_t i = 1u; i < overflow_base.images.size(); ++i) overflow_base.images[i].indirect_root = 0u;
		for (size_t i = 1u; i < overflow_more.images.size(); ++i) overflow_more.images[i].indirect_root = 0u;
		Check(IR::NeedsComputeFallback(plan, overflow_more) == IR::NeedsComputeFallback(plan, overflow_more),
		      "oversized dense specialization query is deterministic");
		Check(IR::FallbackRoomExceeded(plan, overflow_base, overflow_more) &&
		          !IR::FallbackRoomExceeded(plan, overflow_more, overflow_base),
		      "fallback room check handles >8192 dense slot counts deterministically");
	}
}

void CheckBufferBounds(const IR::ResourcePlan& plan, const Texture& texture, bool on) {
	for (const auto mode: {0u, 1u}) {
		const auto live = Materialize(plan, {texture}, 16, mode);
		const auto previous = Materialize(plan, {texture}, 16, 1u - mode);
		Check(live.ok && previous.ok && live.specialization != previous.specialization,
		      "the two live descriptors require different buffer bounds");
		if (!live.ok || !previous.ok) return;
		auto ready = previous.specialization;
		IR::ReadStridesAtRunTime(plan, ready);
		IR::ResourceSnapshot aligned;
		const bool fits = IR::AlignResources(plan, live.snapshot, live.specialization, ready, &aligned);
		Check(fits == on && (!fits || aligned.buffers == live.snapshot.buffers),
		      "a runtime stride pipeline binds the current descriptor in either bounds mode");
		Check(!IR::AlignResources(plan, live.snapshot, live.specialization, previous.specialization, nullptr),
		      "a baked stride pipeline keeps its own bounds mode");
		const auto exact = Materialize(plan, {texture}, 16, 3);
		Check(exact.ok && IR::AlignResources(plan, exact.snapshot, exact.specialization, ready, nullptr) == on,
		      "runtime stride pipelines accept exact byte range checks");
		auto swizzled = ready;
		swizzled.buffers.front().packed_stride ^= 1u << 14u;
		Check(!IR::AlignResources(plan, live.snapshot, live.specialization, swizzled, nullptr),
		      "swizzled addressing keeps its own pipeline");
		const auto zero = Materialize(plan, {texture}, 0, 0);
		Check(zero.ok && !IR::AlignResources(plan, zero.snapshot, zero.specialization, ready, nullptr),
		      "zero stride out-of-bounds accesses keep their own pipeline");
	}
}

void FallbackFirstOnlyBeyondArms(const IR::ResourcePlan& table_plan, const IR::ResourceSpecialization& table_spec, bool on);
void FallbackRoom(const IR::ResourcePlan& plan);
void FallbackRoomHysteresis(const IR::ResourcePlan& plan);

void Generic(bool on) {
	const auto program = Translate();
	const auto& plan   = program.plan;
	Check(plan.info.images.size() == 1u, "the shader plans one image root");
	if (plan.info.images.size() != 1u) return;
	const auto* source = &plan.descriptor_sources[plan.info.images[0].source];
	Check(source->indirect_descriptor && source->indirect_descriptor->sources.empty() &&
	          !source->indirect_descriptor->key_count.IsEmpty(),
	      "the image root reads a table of descriptors with a counted key");
	if (!source->indirect_descriptor) return;
	const auto a = MakeTexture(TextureA, Format8888);
	const auto b = MakeTexture(TextureB, Format8888);
	const auto c = MakeTexture(TextureC, Format32UInt);

	CheckBufferBounds(plan, a, on);
	const auto floats = Materialize(plan, {a, b});
	const auto plain  = Materialize(plan, {a, a});
	const auto mixed  = Materialize(plan, {a, c});
	Check(floats.ok && plain.ok && mixed.ok, "the three tables materialize");
	if (!floats.ok || !plain.ok || !mixed.ok) return;
	Check(floats.specialization.images[0].indirect_root == 0u &&
	          floats.specialization.images[0].indirect_search_iterations != 0u &&
	          floats.specialization.images.size() == 8u,
	      "two Float descriptors make a searched root with seven candidates");
	Check(plain.specialization.images.size() == 1u &&
	          plain.specialization.images[0].indirect_root == IR::ImageResource::NoIndirectImage,
	      "one descriptor makes a plain root");
	Check(mixed.specialization.images.size() == 8u &&
	          mixed.specialization.images[1].numeric_class == Prospero::TextureNumericClass::Uint,
	      "a Uint descriptor makes Uint candidates");
	Check(!(plain.specialization == floats.specialization) && !(mixed.specialization == floats.specialization),
	      "the three tables have three keys");

	IR::ResourceSnapshot aligned;
	const bool same = IR::AlignResources(plan, floats.snapshot, floats.specialization, floats.specialization, &aligned);
	Check(same == on, "a module serves its own shape");
	if (same) {
		Check(aligned.flattened_srt == floats.snapshot.flattened_srt && aligned.images[0] == floats.snapshot.images[0] &&
		          aligned.images[1] == floats.snapshot.images[1] && SameTexture(aligned.images[1], b),
		      "serving its own shape keeps its tables and the descriptors its keys reach");
	}

	const bool served = IR::AlignResources(plan, plain.snapshot, plain.specialization, floats.specialization, &aligned);
	Check(served == on, "a plain root runs on the searched module");
	if (served) {
		const auto offset = floats.specialization.images[0].indirect_mapping_offset;
		Check(aligned.images.size() == floats.specialization.images.size(), "the snapshot takes the module's layout");
		Check(SameTexture(aligned.images[0], a), "the root keeps the dispatch's descriptor");
		Check(aligned.flattened_srt.size() == floats.snapshot.flattened_srt.size() && aligned.flattened_srt[offset] == 0u,
		      "the plain root searches an empty table, so every key reaches the root");
		Check(std::all_of(aligned.images.begin() + 1, aligned.images.end(),
		                  [](const IR::DescriptorValue& value) { return value.dwords[0] == 0u; }),
		      "candidates the dispatch never reaches are null");
	}
	Check(!IR::AlignResources(plan, floats.snapshot, floats.specialization, plain.specialization, nullptr),
	      "a searched root never runs on the plain module");
	Check(!IR::AlignResources(plan, mixed.snapshot, mixed.specialization, floats.specialization, nullptr),
	      "a Uint candidate never runs on Float candidates");
	Check(!IR::AlignResources(plan, floats.snapshot, floats.specialization, mixed.specialization, nullptr),
	      "a Float candidate never runs on Uint candidates");

	IR::ResourceSpecialization                         widened;
	if (!on) {
		uint32_t readiness = 0;
		const std::array modules {IR::ComputeModuleState {.specialization = &mixed.specialization}};
		const IR::ComputeModuleProbe probe {
		    .built = [&](size_t) { ++readiness; return true; },
		    .pipeline_ready = [&](size_t) { ++readiness; return true; }};
		auto snapshot = mixed.snapshot;
		const auto choice = IR::ServeComputeDispatch(plan, modules, SIZE_MAX, SIZE_MAX, false, snapshot,
		                                             mixed.specialization, IR::SrtRuntime {}, 0u, &probe);
		Check(choice.index == SIZE_MAX && choice.align.step == IR::ServeRefusal::Step::Disabled &&
		          choice.rebind.step == IR::ServeRefusal::Step::Disabled,
		      "disabled compute variants reject a ready compatible module");
		Check(readiness == 0u, "disabled compute variants never probe module readiness");
	}
	const std::array<const IR::ResourceSpecialization*, 1> known {&floats.specialization};
	const bool widens = IR::WidenSpecialization(plan, mixed.snapshot, mixed.specialization, known, widened);
	Check(widens == on, "a new shape widens over the known one");
	if (!widens) return;
	const auto count = [&](Prospero::TextureNumericClass type) {
		return std::count_if(widened.images.begin() + 1, widened.images.end(),
		                     [&](const auto& image) { return image.numeric_class == type; });
	};
	Check(count(Prospero::TextureNumericClass::Uint) == 15 && count(Prospero::TextureNumericClass::Float) == 7,
	      "the widened shape holds the known Float candidates and room for twice the new Uint ones");
	Check(widened.images[0].indirect_mapping_offset == floats.specialization.images[0].indirect_mapping_offset,
	      "the widened table starts where the SRT ends");

	const bool takes_mixed = IR::AlignResources(plan, mixed.snapshot, mixed.specialization, widened, &aligned);
	Check(takes_mixed, "the widened module serves the dispatch that made it");
	if (takes_mixed) {
		const auto child = ChildFor(widened, aligned, 1u);
		Check(child != 0u && child != UINT32_MAX && SameTexture(aligned.images[child], c) &&
		          widened.images[child].numeric_class == Prospero::TextureNumericClass::Uint,
		      "key 1 reaches the Uint descriptor in a Uint slot");
		Check(ChildFor(widened, aligned, 0u) == 0u, "key 0 reaches the root");
	}
	const bool takes_floats = IR::AlignResources(plan, floats.snapshot, floats.specialization, widened, &aligned);
	Check(takes_floats, "the widened module serves the Float shape");
	if (takes_floats) {
		const auto child = ChildFor(widened, aligned, 1u);
		Check(child != 0u && child != UINT32_MAX && SameTexture(aligned.images[child], b) &&
		          widened.images[child].numeric_class == Prospero::TextureNumericClass::Float,
		      "key 1 reaches the second Float descriptor in a Float slot");
	}
	Check(IR::AlignResources(plan, plain.snapshot, plain.specialization, widened, nullptr),
	      "the widened module serves the plain shape");
	LazyReadiness(plan, floats.specialization, widened, a, c, on);
	ReadyModuleGuards(plan, widened, a, c);
	FallbackFirstOnlyBeyondArms(plan, floats.specialization, on);
	FallbackRoom(plan);
	FallbackRoomHysteresis(plan);
}

void FallbackRoomHysteresis(const IR::ResourcePlan& plan) {
	const auto table_of = [](uint32_t candidates) {
		std::vector<Texture> textures;
		for (uint32_t index = 0; index < candidates; ++index)
			textures.push_back(MakeTexture(TextureA + uint64_t {index} * 0x1000u, Format8888));
		return textures;
	};
	std::array<uint32_t, 16> user_data {};
	auto                     first = Materialize(plan, table_of(2u), 0, 3, &user_data);
	Check(first.ok, "the first dispatch of two candidates materializes");
	if (!first.ok) return;
	IR::ResourceSpecialization fallback;
	{
		const IR::SrtRuntime runtime {.user_data = user_data, .read_specialization_memory = ReadMemory};
		IR::ResourceSnapshot snapshot;
		Check(IR::MaterializeFallbackResources(plan, runtime, snapshot, fallback), "the first fallback materializes");
	}
	uint32_t rebuilds = 0;
	for (const uint32_t candidates: {3u, 9u, 10u, 8u, 9u, 10u, 8u}) {
		auto dispatch = Materialize(plan, table_of(candidates), 0, 3, &user_data);
		if (!dispatch.ok) continue;
		if (!IR::FallbackRoomExceeded(plan, fallback, dispatch.specialization)) continue;
		++rebuilds;
		const std::array<const IR::ResourceSpecialization*, 1> known {&dispatch.specialization};
		const IR::SrtRuntime runtime {.user_data = user_data, .read_specialization_memory = ReadMemory};
		IR::ResourceSnapshot snapshot;
		IR::ResourceSpecialization rebuilt;
		if (IR::MaterializeFallbackResources(plan, runtime, snapshot, rebuilt, known)) fallback = std::move(rebuilt);
	}
	Check(rebuilds == 1u, "candidates growing to nine then moving by one rebuild the fallback once, not " + std::to_string(rebuilds));
}

void FallbackRoom(const IR::ResourcePlan& plan) {
	std::vector<Texture> many;
	for (uint32_t index = 0; index < 9u; ++index) many.push_back(MakeTexture(TextureA + uint64_t {index} * 0x1000u, Format8888));
	const auto small = Materialize(plan, {MakeTexture(TextureA, Format8888), MakeTexture(TextureB, Format8888)});
	const auto large = Materialize(plan, many);
	Check(small.ok && large.ok && large.specialization.images.size() > small.specialization.images.size(),
	      "nine distinct candidates need more slots than two");
	if (!small.ok || !large.ok) return;
	Check(IR::FallbackRoomExceeded(plan, small.specialization, large.specialization),
	      "a dispatch with more candidates than the fallback has slots exceeds the fallback's room");
	Check(!IR::FallbackRoomExceeded(plan, large.specialization, small.specialization) &&
	          !IR::FallbackRoomExceeded(plan, small.specialization, small.specialization),
	      "a dispatch that fits the fallback's slots does not exceed its room");
}

void FallbackFirstOnlyBeyondArms(const IR::ResourcePlan& table_plan, const IR::ResourceSpecialization& table_spec, bool on) {
	constexpr std::array<uint32_t, 8> words {0x7e000280u, 0x7e020280u, 0xf0001f08u, 0x00000200u,
	                                         0xbf8c3f70u, 0xe0780000u, 0x80020200u, 0xbf810000u};
	ShaderComputeInputInfo info;
	info.wave_size          = 64;
	info.host_subgroup_size = 64;
	info.threads_num[0]     = 64;
	info.threads_num[1]     = 1;
	info.threads_num[2]     = 1;
	info.thread_ids_num     = 1;
	std::array<uint32_t, 16> user_data {};
	const auto texture = MakeTexture(TextureA, Format32UInt);
	std::copy(texture.begin(), texture.end(), user_data.begin());
	user_data[8]  = static_cast<uint32_t>(OutputAddress);
	user_data[9]  = static_cast<uint32_t>(OutputAddress >> 32u);
	user_data[10] = 64u;
	user_data[11] = 0xfacu | (Format32UInt << 12u) | (1u << 24u) | (3u << 28u);
	const std::vector<uint32_t> code(words.begin(), words.end());
	Recompiler::CompileOptions  options;
	options.stage              = ShaderType::Compute;
	options.wave_size          = 64;
	options.shader_hash        = 0x9e2u;
	options.dump_ir            = false;
	options.user_data          = user_data;
	options.input_info.compute = &info;
	const auto source     = Recompiler::PrepareShaderSource(code, options);
	auto       translated = Recompiler::TranslateProgram(source.decoded, options);
	const auto plan       = IR::ExtractResourcePlan(translated.program);
	const IR::SrtRuntime       runtime {.user_data = user_data, .read_specialization_memory = ReadMemory};
	IR::ResourceSnapshot       snapshot;
	IR::ResourceSpecialization natural;
	Check(plan.info.images.size() == 1u && IR::MaterializeResources(plan, runtime, snapshot, natural),
	      "a program with one direct image materializes");
	if (natural.images.size() != 1u) return;
	Check(IR::NeedsComputeFallback(plan, natural), "a direct sampled image gives the program a fallback with arms");
	Check(!IR::ComputeFallbackFirst(plan, natural),
	      "a fallback needed only for image arms is not built before the natural variant");
	Check(IR::ComputeFallbackFirst(table_plan, table_spec) == IR::NeedsComputeFallback(table_plan, table_spec),
	      "a fallback needed for a table of descriptors is still built first");
	(void)on;
}

}

static void CheckPipelineInputFingerprints() {
	using namespace PipelineInputAudit;
	VkDescriptorSetLayoutBinding binding {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
	VkDescriptorSetLayoutCreateInfo set {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
	set.bindingCount = 1;
	set.pBindings = &binding;
	const auto original = DescriptorLayout(set);
	const auto copy = binding;
	set.pBindings = &copy;
	Check(original && original == DescriptorLayout(set), "layout audit ignores host addresses");
	set.pBindings = &binding;
	binding.descriptorCount = 2;
	Check(original != DescriptorLayout(set), "layout audit detects descriptor count changes");
	binding = copy;
	VkDescriptorBindingFlags flag = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
	VkDescriptorSetLayoutBindingFlagsCreateInfo flags {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
	flags.bindingCount = 1;
	flags.pBindingFlags = &flag;
	set.pNext = &flags;
	Check(original != DescriptorLayout(set), "layout audit includes binding flags");
	VkBaseInStructure unknown {VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr};
	set.pNext = &unknown;
	Check(!DescriptorLayout(set), "unknown layout extensions are not equal to known inputs");
	VkPushConstantRange range {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
	VkDescriptorSetLayout fake_set = VK_NULL_HANDLE;
	VkPipelineLayoutCreateInfo layout {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
	layout.setLayoutCount = 1;
	layout.pSetLayouts = &fake_set;
	layout.pushConstantRangeCount = 1;
	layout.pPushConstantRanges = &range;
	const auto lookup = [&](VkDescriptorSetLayout) { return original; };
	const auto layout_hash = Layout(layout, lookup);
	range.size = 32;
	Check(layout_hash && layout_hash != Layout(layout, lookup), "layout audit includes push constant ranges");
	Check(!Layout(layout, [](VkDescriptorSetLayout) { return std::optional<uint64_t> {}; }),
	      "an untracked descriptor layout stays unknown");
	uint32_t data = 64;
	VkSpecializationMapEntry entry {0, 0, sizeof(data)};
	VkSpecializationInfo spec {1, &entry, sizeof(data), &data};
	const auto spec_hash = Specialization(&spec);
	data = 32;
	Check(spec_hash && spec_hash != Specialization(&spec), "specialization audit includes values");
	data = 64;
	entry.constantID = 1;
	Check(spec_hash != Specialization(&spec), "specialization audit includes constant IDs");
	entry.offset = sizeof(data);
	Check(!Specialization(&spec), "invalid specialization ranges are rejected");
}

int main() {
	CheckPipelineInputFingerprints();
	const char* setting = std::getenv("KYTY_GENERIC_COMPUTE_VARIANT");
	const bool  on      = setting == nullptr || std::strcmp(setting, "0") != 0;
	IR::SetComputeIndirectFloors(256, 8);
	if (!MapGuest()) {
		std::fprintf(stderr, "FAILED: the guest region could not be mapped\n");
		return 1;
	}
	CheckComputeQueueKeys();
	Generic(on);
	CheckTableBankLayout();
	CheckRuntimeTableLayout();
	CheckStoredFormatLayout();
	RebindTableAndHeap(on);
	if (g_failures != 0) {
		std::fprintf(stderr, "%d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("kyty_shim_generic_compute_variants%s: ok\n", on ? "" : "_off");
	return 0;
}
