#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/shader/recompiler/ir/passes/LoopGuard.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <map>
#include <memory>
#include <span>
#include <vector>

namespace {

using Libs::Graphics::AheadRefusal;
using Libs::Graphics::GuestReadLog;
using Libs::Graphics::StaleRead;
namespace IR = Libs::Graphics::ShaderRecompiler::IR;

int g_failures = 0;

void Check(bool condition, const char* what) {
	if (!condition) {
		std::fprintf(stderr, "FAILED: %s\n", what);
		++g_failures;
	}
}

void EmptyLog() {
	GuestReadLog log;
	log.Clear();
	Check(!log.Failed() && log.Refusal() == AheadRefusal::None, "a cleared log has no refusal");
	Check(log.StillValid() && log.Stale() == StaleRead::None, "a log without reads stays valid");
}

void UnbackedRead() {
	GuestReadLog log;
	log.Clear();
	uint32_t value = 0;
	Check(!log.Read(0x1000, &value, sizeof(value), false), "a read outside the guest backing is refused");
	Check(log.Failed() && log.Refusal() == AheadRefusal::Read, "the refusal names the read");
	log.Fail(AheadRefusal::Stage);
	Check(log.Refusal() == AheadRefusal::Read, "a later refusal keeps the first cause");
	Check(!log.StillValid() && log.Stale() == StaleRead::Failed, "revalidation refuses a failed resolution as failed");
	log.Clear();
	Check(!log.Failed() && log.Refusal() == AheadRefusal::None, "clearing forgets the refusal");
	Check(log.Stale() == StaleRead::None, "clearing forgets the stale read");
	Check(log.StillValid() && log.Stale() == StaleRead::None, "a cleared log is valid again");
}

void EmptyRead() {
	GuestReadLog log;
	log.Clear();
	uint32_t value = 0;
	Check(!log.Read(0x200000000ull, &value, 0, false), "an empty read is refused");
	Check(log.Refusal() == AheadRefusal::Read, "an empty read is a read refusal");
}

void EachCause() {
	for (auto cause: {AheadRefusal::Stage, AheadRefusal::Compiling, AheadRefusal::Shape, AheadRefusal::Calls,
	                  AheadRefusal::ImageHeap, AheadRefusal::Materialize, AheadRefusal::Variant,
	                  AheadRefusal::GpuVariant}) {
		GuestReadLog log;
		log.Clear();
		log.Fail(cause);
		Check(log.Failed() && log.Refusal() == cause, "each refusal is kept as given");
		Check(!log.StillValid() && log.Stale() == StaleRead::Failed, "each refused resolution fails revalidation");
	}
}

struct alignas(64) GuestWords {
	std::array<uint32_t, 16> words {};
	[[nodiscard]] uint64_t Address(size_t index) const { return reinterpret_cast<uint64_t>(&words[index]); }
};

void RecordAhead(GuestReadLog& log, const GuestWords& guest, std::initializer_list<size_t> indices) {
	std::vector<uint64_t> loads;
	for (const auto index: indices) {
		loads.push_back(guest.Address(index));
		loads.push_back(uint64_t {IR::NoFlatSlot} << 32u | guest.words[index]);
	}
	log.RecordLoads(loads);
}

void AroundReadThenGpuWrite() {
	static GuestWords guest;
	guest.words = {0x11u, 0x22u, 0x33u, 0x44u};
	GuestReadLog log;
	log.Clear();
	RecordAhead(log, guest, {0, 1, 2});
	std::vector<uint64_t> around {guest.Address(1)};
	log.NoteAroundLoads(around);
	Check(log.ReadAroundGpuWrites(), "a log with a word read around GPU writes says so");
	Check(log.StillValid() && log.Stale() == StaleRead::None, "words read around GPU writes still hold when nothing wrote them");
	guest.words[1] = 0x99u;
	Check(!log.StillValid(), "a GPU write between Resolve and Execute on a word read around it fails revalidation");
	Check(log.Stale() == StaleRead::AroundGpuWrite, "the refusal names the GPU write since the read around it");
	GuestReadLog again;
	again.Clear();
	RecordAhead(again, guest, {0, 1, 2});
	Check(again.StillValid() && again.Stale() == StaleRead::None, "the resolution redone by Execute holds");
	Check(!again.ReadAroundGpuWrites(), "the resolution redone by Execute read nothing around GPU writes");
	log.Clear();
	Check(!log.ReadAroundGpuWrites(), "clearing forgets the reads around GPU writes");
}

void OtherWordWrite() {
	static GuestWords guest;
	guest.words = {0x11u, 0x22u, 0x33u, 0x44u, 0x55u};
	GuestReadLog log;
	log.Clear();
	RecordAhead(log, guest, {0, 1});
	RecordAhead(log, guest, {4});
	std::vector<uint64_t> around {guest.Address(4)};
	log.NoteAroundLoads(around);
	guest.words[0] = 0x77u;
	Check(!log.StillValid() && log.Stale() == StaleRead::CpuWrite,
	      "a write to a word Resolve read directly stays a CPU write");
}

void AroundAddressOutsideReads() {
	static GuestWords guest;
	guest.words = {0x11u, 0x22u, 0x33u, 0x44u};
	GuestReadLog log;
	log.Clear();
	RecordAhead(log, guest, {0});
	std::vector<uint64_t> around {guest.Address(3)};
	log.NoteAroundLoads(around);
	Check(!log.ReadAroundGpuWrites(), "an address read around that the log did not record marks nothing");
	std::vector<uint64_t> none;
	log.NoteAroundLoads(none);
	Check(!log.ReadAroundGpuWrites(), "no address read around marks nothing");
}

using Wave = std::array<uint32_t, 64>;

constexpr uint32_t WalkLimit      = 16;
constexpr uint32_t RecordedLeaves = 512;
constexpr uint32_t Terminator     = 0x80000000u;
constexpr uint32_t Waves          = 4;

struct WalkResult {
	uint32_t marks = 0;
	Wave     cursor {};
};

WalkResult WalkLeaves(const Wave& start, uint32_t records, std::span<const uint32_t> entries) {
	using namespace Libs::Graphics::ShaderRecompiler;
	using namespace IR;
	using Op = ValueOpcode;
	Program program;
	for (uint32_t id = 0; id < 5; ++id) {
		auto& block = *program.block_storage.emplace_back(std::make_unique<Block>());
		block.id    = id;
		program.blocks.push_back(&block);
	}
	auto& entry  = *program.blocks[0];
	auto& header = *program.blocks[1];
	auto& test   = *program.blocks[2];
	auto& latch  = *program.blocks[3];
	auto& exit   = *program.blocks[4];
	const auto link = [](Block& from, Block& to) {
		from.terminator.kind       = CFG::TerminatorKind::Branch;
		from.terminator.true_block = &to;
		from.AddBranch(&to);
	};
	link(entry, header);
	link(header, test);
	link(test, latch);
	link(latch, header);
	header.terminator.loop_header    = true;
	header.terminator.merge_block    = &exit;
	header.terminator.continue_block = &latch;
	test.terminator.kind             = CFG::TerminatorKind::ConditionalBranch;
	test.terminator.false_block      = &exit;
	test.AddBranch(&exit);
	exit.terminator.kind = CFG::TerminatorKind::Return;
	const Value first(&entry.AppendNewInst(Op::GetUserData, {Value(static_cast<ScalarReg>(0))}));
	const Value bound(&entry.AppendNewInst(Op::GetUserData, {Value(static_cast<ScalarReg>(1))}));
	auto&       cursor  = header.AppendNewInst(Op::Phi, {}, static_cast<uint64_t>(Type::U32));
	auto&       payload = header.AppendNewInst(Op::Phi, {}, static_cast<uint64_t>(Type::U32));
	cursor.AddPhiOperand(&entry, first);
	payload.AddPhiOperand(&entry, Value(0u));
	const Value end(&test.AppendNewInst(Op::BitwiseAnd32, {Value(&payload), Value(Terminator)}));
	const Value live(&test.AppendNewInst(Op::IEqual32, {end, Value(0u)}));
	test.condition = Value(&test.AppendNewInst(Op::ConditionRef, {live},
	                                           static_cast<uint64_t>(CFG::BranchCondition::ExecNonZero)));
	auto& memory = program.memory_info.emplace_back();
	memory.kind  = ResourceKind::IndirectBuffer;
	memory.idxen = true;
	const Value resource(&latch.AppendNewInst(Op::GetBufferResource, {Value(0u), Value(0u), bound, Value(1u << 12u)}));
	const Value loaded(&latch.AppendNewInst(Op::LoadBufferU32, {resource, Value(&cursor), Value(0u), Value(0u), live}));
	payload.AddPhiOperand(&latch, Value(&latch.AppendNewInst(Op::SelectU32, {live, loaded, Value(&payload)})));
	const Value next(&latch.AppendNewInst(Op::IAdd32, {Value(&cursor), Value(1u)}));
	cursor.AddPhiOperand(&latch, Value(&latch.AppendNewInst(Op::SelectU32, {live, next, Value(&cursor)})));
	exit.AppendNewInst(Op::ReferenceU32, {Value(&cursor)});
	const auto guards = GuardComputeLoops(program, WalkLimit, false, {});
	Check(guards.guarded == 1, "the leaf walk is guarded");

	WalkResult                  result;
	std::map<const Inst*, Wave> values;
	values[first.Instruction()] = start;
	values[bound.Instruction()].fill(records);
	const auto read = [&](Value value, size_t lane) -> uint32_t {
		if (const auto* inst = value.TryInstruction()) return values.at(inst)[lane];
		return value.GetType() == Type::U1 ? value.U1() : value.U32();
	};
	const auto run = [&](const Block& block, const Block* from) {
		std::map<const Inst*, Wave> phis;
		for (auto& inst: block) {
			if (inst.GetOpcode() != Op::Phi) break;
			const auto source = inst.Arg(inst.PhiBlock(0) == from ? 0 : 1);
			for (size_t lane = 0; lane < 64; ++lane) phis[&inst][lane] = read(source, lane);
		}
		for (const auto& [inst, wave]: phis) values[inst] = wave;
		for (auto& inst: block) {
			const auto op = inst.GetOpcode();
			if (op == Op::Phi || op == Op::GetBufferResource || op == Op::ReferenceU32) continue;
			auto& output = values[&inst];
			if (op == Op::ConditionRef) {
				const auto& predicate = values.at(inst.Arg(0).Instruction());
				output.fill(std::ranges::any_of(predicate, [](uint32_t v) { return v != 0; }));
				continue;
			}
			for (size_t lane = 0; lane < 64; ++lane) {
				const auto arg = [&](size_t n) { return read(inst.Arg(n), lane); };
				switch (op) {
					case Op::LoadBufferU32: {
						const auto index = arg(1);
						const auto limit = read(inst.Arg(0).Instruction()->Arg(2), lane);
						output[lane] = arg(4) != 0 && index < limit && index < entries.size() ? entries[index] : 0u;
						break;
					}
					case Op::SelectU32: output[lane] = arg(0) != 0 ? arg(1) : arg(2); break;
					case Op::IAdd32: output[lane] = arg(0) + arg(1); break;
					case Op::ISub32: output[lane] = arg(0) - arg(1); break;
					case Op::BitwiseAnd32: output[lane] = arg(0) & arg(1); break;
					case Op::IEqual32: output[lane] = arg(0) == arg(1); break;
					case Op::INotEqual32: output[lane] = arg(0) != arg(1); break;
					case Op::ULessThan32: output[lane] = arg(0) < arg(1); break;
					case Op::ULessThanEqual32: output[lane] = arg(0) <= arg(1); break;
					case Op::UGreaterThanEqual32: output[lane] = arg(0) >= arg(1); break;
					case Op::LogicalNot: output[lane] = arg(0) == 0; break;
					case Op::LogicalAnd: output[lane] = arg(0) != 0 && arg(1) != 0; break;
					case Op::LogicalOr: output[lane] = arg(0) != 0 || arg(1) != 0; break;
					case Op::LogicalXor: output[lane] = (arg(0) != 0) != (arg(1) != 0); break;
					case Op::LoopGuardMark: result.marks += arg(0) != 0; break;
					default: Check(false, "the leaf walk uses only the operations of the interpreter"); return;
				}
			}
		}
	};
	const Block* from = &entry;
	for (uint32_t turn = 0; turn <= WalkLimit + 1; ++turn) {
		run(header, from);
		run(test, &header);
		if (read(test.condition, 0) == 0) break;
		run(latch, &test);
		from = &latch;
	}
	result.cursor = values.at(&cursor);
	return result;
}

uint32_t WalkMarks(uint32_t records, std::span<const uint32_t> entries) {
	uint32_t marks = 0;
	for (uint32_t wave = 0; wave < Waves; ++wave) {
		Wave start {};
		for (uint32_t lane = 0; lane < 64; ++lane) start[lane] = RecordedLeaves - 1u - (wave * 64u + lane) % 4u;
		const auto result = WalkLeaves(start, records, entries);
		marks += result.marks;
		if (result.marks == 0) {
			Check(std::ranges::all_of(result.cursor, [](uint32_t cursor) { return cursor == RecordedLeaves + 1u; }),
			      "every lane leaves the walk after the terminating entry");
		}
	}
	return marks;
}

void SelfSizedHeaderWords() {
	struct alignas(64) Blob {
		std::array<uint32_t, 64> header {};
	};
	static Blob                                        blob;
	static std::array<uint32_t, RecordedLeaves + 2u> entries {};
	static GuestWords                                  other;
	std::fill(entries.begin(), entries.end(), 1u);
	entries[RecordedLeaves] = Terminator;
	blob.header[0x60 / 4]  = RecordedLeaves;
	other.words[0]          = 0x55u;
	const auto base         = reinterpret_cast<uint64_t>(&blob);
	GuestReadLog log;
	log.Clear();
	log.RecordLoad(base + 0x60, RecordedLeaves, 0);
	log.RecordLoad(other.Address(0), 0x55u, 1);
	IR::CompiledShaderInfo program;
	program.user_data_base = 0;
	program.bindings.descriptor_counts[static_cast<size_t>(IR::DescriptorBindingKind::FlattenedSrt)] = 1u;
	program.info.self_sized_buffers.push_back({.base_low_register = 0, .base_high_register = 1, .written = false});
	std::array<IR::ResourceSnapshot, 1> resources;
	resources[0].user_data     = {static_cast<uint32_t>(base), static_cast<uint32_t>(base >> 32u)};
	resources[0].flattened_srt = {0u, 0u};
	log.RefreshFlatLoads(resources, true, &program);
	const auto& copies = resources[0].gpu_flat_loads;
	Check(std::ranges::any_of(copies, [&](const auto& load) { return load.address == base + 0x60 && load.slot == 0; }),
	      "a size word in the header of a buffer sized by its own memory is copied on the GPU when the dispatch runs");
	Check(std::ranges::none_of(copies, [&](const auto& load) { return load.address == other.Address(0); }),
	      "a word outside such a header stays a CPU read");
	Check(resources[0].flattened_srt[1] == 0x55u, "the CPU read keeps the value of the word");
	Check(WalkMarks(RecordedLeaves, entries) == Waves * 64u,
	      "the count read when the dispatch was recorded leaves 256 lanes at the loop guard");
	blob.header[0x60 / 4] = RecordedLeaves + 1u;
	for (const auto& load: copies) {
		std::memcpy(&resources[0].flattened_srt[load.slot], reinterpret_cast<const void*>(load.address),
		            load.count * sizeof(uint32_t));
	}
	Check(resources[0].flattened_srt[0] == RecordedLeaves + 1u, "the GPU copy reads the count the earlier pass wrote");
	Check(WalkMarks(resources[0].flattened_srt[0], entries) == 0u,
	      "with the count of the dispatch time no lane reaches the loop guard");
}

struct RecordingHeap final: IR::ImageHeapSource {
	bool                         fail = false;
	uint32_t                     calls = 0;
	const void*                  owner = nullptr;
	uint32_t                     resource = 0;
	std::vector<uint32_t>        kinds;
	std::vector<IR::DescriptorValue> values;
	std::vector<std::vector<IR::DescriptorValue>> call_values;
	IR::ImageResource            root;
	uint64_t                     table_base = 0;
	bool                         table = false;

	bool Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& view) override {
		if (fail || request.root == nullptr) return false;
		root       = *request.root;
		table_base = request.base;
		table      = request.table;
		kinds.assign(request.fixed_kinds.begin(), request.fixed_kinds.end());
		view = {.slots = 0x1111222233330000ull + ++calls, .slot_count = 7u};
		return true;
	}
	bool AcquireList(const IR::ImageHeapList& list, IR::ImageHeapView& view) override {
		if (fail || list.root == nullptr) return false;
		owner    = list.owner;
		resource = list.resource;
		root     = *list.root;
		kinds.assign(list.fixed_kinds.begin(), list.fixed_kinds.end());
		values.assign(list.values.begin(), list.values.end());
		call_values.emplace_back(list.values.begin(), list.values.end());
		view = {.slots = 0x4444555566660000ull + ++calls, .slot_count = 2u};
		return true;
	}
	bool NullSlots(IR::ImageHeapView& view) override {
		if (fail) return false;
		view = {.slots = 0x7777000000000000ull + ++calls, .slot_count = 1u};
		return true;
	}
};

void WriteView(std::vector<uint32_t>& flat, uint32_t offset, const IR::ImageHeapView& view) {
	flat[offset]      = view.slot_count;
	flat[offset + 1u] = static_cast<uint32_t>(view.slots);
	flat[offset + 2u] = static_cast<uint32_t>(view.slots >> 32u);
}

void DeferredHeapAcquisition() {
	using Libs::Graphics::DeferredImageHeap;
	Libs::Graphics::ProgramResolution ahead;
	ahead.Reset();
	ahead.stages = 1;
	auto& flat   = ahead.resources[0].flattened_srt;
	flat.assign(12u, 0u);
	DeferredImageHeap recorder(ahead.heap_requests[0]);
	IR::ImageResource root;
	root.heap         = true;
	root.skip_degamma = true;
	const std::array<uint32_t, 3> kinds {1u, 3u, 5u};
	IR::DescriptorValue           texture {.dword_count = 8u};
	texture.dwords[0] = 0x12345678u;
	IR::ImageHeapView view;
	Check(!recorder.AcquireList({.owner = &ahead, .resource = 3u, .root = &root, .values = std::span(&texture, 1u)}, view),
	      "a list without fixed arms is not deferred");
	Check(recorder.AcquireList({.owner       = &ahead,
	                            .resource    = 3u,
	                            .root        = &root,
	                            .values      = std::span(&texture, 1u),
	                            .fixed_kinds = kinds},
	                           view) &&
	          view.slot_count == DeferredImageHeap::Slots,
	      "a fixed list is deferred with a placeholder view");
	WriteView(flat, 2u, view);
	Check(recorder.Acquire({.base = 0x10000u, .size = 0x100u, .step = 32u, .first = 0u, .count = 4u, .root = &root, .table = true},
	                       view),
	      "a table is deferred");
	WriteView(flat, 6u, view);
	Check(recorder.NullSlots(view), "null slots are deferred");
	WriteView(flat, 9u, view);
	Libs::Graphics::ShaderModule module;
	module.info.info.images.resize(3u);
	const std::array<uint32_t, 3> offsets {2u, 6u, 9u};
	for (uint32_t i = 0; i < 3u; ++i) {
		module.info.info.images[i].heap                    = true;
		module.info.info.images[i].indirect_root           = i;
		module.info.info.images[i].indirect_mapping_offset = offsets[i];
	}
	Check(Libs::Graphics::PlaceDeferredHeap(module, ahead.resources[0], ahead.heap_requests[0]),
	      "each heap root of the module finds its deferred request");
	RecordingHeap heap;
	Check(ahead.AcquireDeferredHeap(heap), "the deferred requests are acquired at the draw");
	Check(heap.calls == 3u && flat[2] == 2u && flat[3] == 0x66660001u && flat[4] == 0x44445555u && flat[6] == 7u &&
	          flat[7] == 0x33330002u && flat[8] == 0x11112222u && flat[9] == 1u && flat[10] == 3u && flat[11] == 0x77770000u,
	      "the views of the heap replace the placeholders at the offsets of the heap roots");
	Check(heap.owner == &ahead && heap.resource == 3u && heap.values.size() == 1u && heap.values[0].dwords[0] == 0x12345678u &&
	          heap.root.skip_degamma && heap.table && heap.table_base == 0x10000u,
	      "the heap receives the recorded owner, resource, T# values, profile and table");
	RecordingHeap full;
	full.fail = true;
	Check(!ahead.AcquireDeferredHeap(full), "a failed acquisition at the draw refuses the resolution ahead");
	auto stale = ahead.resources[0];
	stale.flattened_srt[6] = 0u;
	auto requests = ahead.heap_requests[0];
	for (auto& request: requests) request.offset = UINT32_MAX;
	Check(!Libs::Graphics::PlaceDeferredHeap(module, stale, requests), "a heap root without a deferred request is refused");

	std::vector<Libs::Graphics::DeferredHeapRequest> compute_table_reqs;
	DeferredImageHeap                                compute_table_heap(compute_table_reqs, false);
	Check(!compute_table_heap.Refused(), "compute deferred heap starts unrefused");
	Check(!compute_table_heap.Acquire(
	          {.base = 0x10000u, .size = 0x100u, .step = 32u, .first = 0u, .count = 4u, .root = &root, .table = true},
	          view) &&
	          compute_table_heap.Refused(),
	      "compute deferred heap refuses bare table acquisition without fixed arms");
	std::vector<Libs::Graphics::DeferredHeapRequest> compute_var_list_reqs;
	DeferredImageHeap                                compute_var_list_heap(compute_var_list_reqs, false);
	Check(!compute_var_list_heap.AcquireList(
	          {.owner = &ahead, .resource = 0u, .root = &root, .values = std::span(&texture, 1u)}, view) &&
	          compute_var_list_heap.Refused(),
	      "compute deferred heap refuses variable list without fixed arms");
	std::vector<Libs::Graphics::DeferredHeapRequest> compute_ok_reqs;
	DeferredImageHeap                                compute_ok_heap(compute_ok_reqs, false);
	Check(compute_ok_heap.Acquire({.base        = 0x10000u,
	                               .size        = 0x100u,
	                               .step        = 32u,
	                               .first       = 0u,
	                               .count       = 4u,
	                               .root        = &root,
	                               .table       = false,
	                               .fixed_kinds = kinds},
	                              view) &&
	          compute_ok_heap.AcquireList({.owner       = &ahead,
	                                       .resource    = 1u,
	                                       .root        = &root,
	                                       .values      = std::span(&texture, 1u),
	                                       .fixed_kinds = kinds},
	                                      view) &&
	          compute_ok_heap.NullSlots(view) && !compute_ok_heap.Refused(),
	      "compute deferred heap accepts fixed-arm tables, fixed-arm lists, and null slots");

	std::vector<Libs::Graphics::DeferredHeapRequest> generic_reqs;
	DeferredImageHeap                                generic_heap(generic_reqs, true);
	Check(!generic_heap.Acquire({.base  = 0x10000u,
	                             .size  = 0x100u,
	                             .step  = 32u,
	                             .first = 0u,
	                             .count = 4u,
	                             .root  = &root,
	                             .table = false},
	                            view) &&
	          !generic_heap.Refused(),
	      "generic deferred heap declines unsupported Acquire without marking Refused");
	Check(!generic_heap.AcquireList(
	          {.owner = &ahead, .resource = 0u, .root = &root, .values = std::span(&texture, 1u)}, view) &&
	          !generic_heap.Refused(),
	      "generic deferred heap declines variable AcquireList without marking Refused");

	alignas(64) static std::array<uint32_t, 8> tsharp {};
	tsharp             = {0xaaaaaaaau, 0xbbbbbbbbu, 0xccccccccu, 0xddddddddu,
	                      0x11111111u, 0x00100100u, 0x00200011u, 0x22222222u};
	IR::ResourcePlan plan;
	plan.descriptor_sources.resize(1u);
	plan.descriptor_refresh.assign(1u, IR::DescriptorRefresh::Image);
	IR::ImageResource live_res;
	live_res.source                  = 0u;
	live_res.heap                    = true;
	live_res.indirect_root           = 0u;
	live_res.indirect_mapping_offset = 0u;
	IR::ImageResource zero_res       = live_res;
	zero_res.indirect_root           = 1u;
	zero_res.indirect_mapping_offset = 3u;
	plan.info.images.push_back(live_res);
	plan.info.images.push_back(zero_res);

	Libs::Graphics::ProgramResolution refresh_ahead;
	refresh_ahead.Reset();
	refresh_ahead.stages   = 1u;
	refresh_ahead.plans[0] = &plan;
	auto& refresh_flat     = refresh_ahead.resources[0].flattened_srt;
	refresh_flat.assign(6u, 0u);
	refresh_ahead.resources[0].images.resize(2u);
	refresh_ahead.resources[0].images[0] = {.dwords = tsharp, .dword_count = 8u};
	refresh_ahead.resources[0].images[1] = {.dword_count = 8u};
	refresh_ahead.reads.SetStage(0u, &plan);
	refresh_ahead.reads.RecordLoad(reinterpret_cast<uint64_t>(&tsharp[5]), tsharp[5], IR::DescriptorSlot(0u, 5u));
	refresh_ahead.reads.RecordLoad(reinterpret_cast<uint64_t>(&tsharp[6]), tsharp[6], IR::DescriptorSlot(0u, 6u));
	DeferredImageHeap refresh_rec(refresh_ahead.heap_requests[0], false);
	Check(refresh_rec.AcquireList({.owner       = &refresh_ahead,
	                               .resource    = 0u,
	                               .root        = &live_res,
	                               .values      = std::span(&refresh_ahead.resources[0].images[0], 1u),
	                               .fixed_kinds = kinds},
	                              view),
	      "deferred refresh records live single-image list");
	WriteView(refresh_flat, 0u, view);
	Check(refresh_rec.AcquireList({.owner       = &refresh_ahead,
	                               .resource    = 1u,
	                               .root        = &zero_res,
	                               .values      = std::span(&refresh_ahead.resources[0].images[1], 1u),
	                               .fixed_kinds = kinds},
	                              view),
	      "deferred refresh records null single-image list");
	WriteView(refresh_flat, 3u, view);
	Libs::Graphics::ShaderModule refresh_module;
	refresh_module.info.info.images = {live_res, zero_res};
	Check(Libs::Graphics::PlaceDeferredHeap(refresh_module, refresh_ahead.resources[0], refresh_ahead.heap_requests[0]),
	      "deferred refresh places both heap roots");
	const uint32_t new_w5 = tsharp[5] ^ 0x00001200u;
	const uint32_t new_w6 = tsharp[6] ^ 0x00000024u;
	tsharp[5]             = new_w5;
	tsharp[6]             = new_w6;
	Check(refresh_ahead.Revalidate() && refresh_ahead.refreshed_words,
	      "image T# refreshable bits revalidate and schedule refresh");
	RecordingHeap refreshed_heap;
	Check(refresh_ahead.AcquireDeferredHeap(refreshed_heap) && refreshed_heap.call_values.size() == 2u,
	      "deferred refresh acquires updated heap lists at dispatch");
	Check(refreshed_heap.call_values[0].size() == 1u &&
	          refreshed_heap.call_values[0][0].dwords[5] == new_w5 &&
	          refreshed_heap.call_values[0][0].dwords[6] == new_w6,
	      "Refreshed T# words 5 and 6 propagate to deferred single-image heap list");
	Check(refreshed_heap.call_values[1].size() == 1u &&
	          std::ranges::all_of(refreshed_heap.call_values[1][0].dwords,
	                              [](uint32_t dword) { return dword == 0u; }),
	      "null all-zero T# in deferred heap list remains all zeroes after refresh");
}

void ManyPagesAndGenerationReset() {
	static_assert(sizeof(GuestReadLog) <= 256u);
	constexpr size_t                                           PageCount = 48;
	alignas(4096) static std::array<std::array<uint32_t, 1024>, PageCount> pages {};
	for (size_t i = 0; i < PageCount; ++i) {
		pages[i][0] = static_cast<uint32_t>(0x1000u + i);
		pages[i][1] = static_cast<uint32_t>(0x2000u + i);
	}
	GuestReadLog log;
	log.Clear();
	for (size_t i = 0; i < PageCount; ++i) {
		log.RecordLoad(reinterpret_cast<uint64_t>(&pages[i][0]), pages[i][0], IR::NoFlatSlot);
		log.RecordLoad(reinterpret_cast<uint64_t>(&pages[i][1]), pages[i][1], IR::NoFlatSlot);
	}
	Check(log.StillValid() && log.Stale() == StaleRead::None,
	      "revalidation succeeds across forty-eight distinct guest pages");
	Check(log.StillValid() && log.Stale() == StaleRead::None,
	      "repeated revalidation succeeds across generation advances");
	pages[41][1] ^= 0xffu;
	Check(!log.StillValid() && log.Stale() == StaleRead::CpuWrite,
	      "mutating a high-index page invalidates revalidation");
	pages[41][1] ^= 0xffu;
	log.Clear();
	log.RecordLoad(reinterpret_cast<uint64_t>(&pages[41][1]), pages[41][1], IR::NoFlatSlot);
	Check(log.StillValid() && log.Stale() == StaleRead::None,
	      "revalidation after Clear accepts fresh reads on previously checked pages");
}

void MultiStageGraphicsFlatLoadRevalidation() {
	struct alignas(64) Blob {
		std::array<uint32_t, 0x100 / 4> header {};
	};
	static Blob blob_ps;
	static Blob blob_vs;
	static Blob blob_gs;
	blob_ps.header[0x60 / 4] = 10u;
	blob_ps.header[0x80 / 4] = 20u;
	blob_ps.header[0xa0 / 4] = 25u;
	blob_vs.header[0x60 / 4] = 30u;
	blob_gs.header[0x60 / 4] = 35u;
	const auto base_ps       = reinterpret_cast<uint64_t>(&blob_ps);
	const auto base_vs       = reinterpret_cast<uint64_t>(&blob_vs);
	const auto base_gs       = reinterpret_cast<uint64_t>(&blob_gs);

	IR::CompiledShaderInfo info_ps;
	info_ps.user_data_base = 0u;
	info_ps.bindings.descriptor_counts[static_cast<size_t>(IR::DescriptorBindingKind::FlattenedSrt)] = 1u;
	info_ps.info.self_sized_buffers.push_back({.base_low_register = 0u, .base_high_register = 1u, .written = false});
	info_ps.info.address_bases.push_back({1u, 2u});

	IR::CompiledShaderInfo info_vs;
	info_vs.user_data_base = 0u;
	info_vs.info.self_sized_buffers.push_back({.base_low_register = 0u, .base_high_register = 1u, .written = false});

	IR::CompiledShaderInfo info_gs;
	info_gs.user_data_base = 0u;
	info_gs.bindings.descriptor_counts[static_cast<size_t>(IR::DescriptorBindingKind::FlattenedSrt)] = 1u;
	info_gs.info.self_sized_buffers.push_back({.base_low_register = 0u, .base_high_register = 1u, .written = false});
	IR::BdaReadSpan gs_bda_span;
	gs_bda_span.low = {.kind = IR::BdaReadWord::Kind::Flat, .value = 0u};
	info_gs.bda_read_plan.spans.push_back(gs_bda_span);

	Libs::Graphics::ProgramResolution res;
	res.Reset();
	res.stages         = 3u;
	res.stage_infos[0] = &info_ps;
	res.stage_infos[1] = &info_vs;
	res.stage_infos[2] = &info_gs;
	res.resources[0].user_data     = {static_cast<uint32_t>(base_ps), static_cast<uint32_t>(base_ps >> 32u)};
	res.resources[0].flattened_srt = {0u, 0u, 0u, 0u};
	res.resources[1].user_data     = {static_cast<uint32_t>(base_vs), static_cast<uint32_t>(base_vs >> 32u)};
	res.resources[1].flattened_srt = {0u};
	res.resources[2].user_data     = {static_cast<uint32_t>(base_gs), static_cast<uint32_t>(base_gs >> 32u)};
	res.resources[2].flattened_srt = {0u};

	res.reads.SetStage(0u);
	res.reads.RecordLoad(base_ps + 0x60, 10u, 0u);
	res.reads.RecordLoad(base_ps + 0x80, 20u, 1u);
	res.reads.RecordLoad(base_ps + 0xa0, 25u, 3u);
	std::array<uint64_t, 1> ps_deferred {base_ps + 0xa0};
	res.reads.NoteDeferredLoads(ps_deferred);

	res.reads.SetStage(1u);
	res.reads.RecordLoad(base_vs + 0x60, 30u, 0u);

	res.reads.SetStage(2u);
	res.reads.RecordLoad(base_gs + 0x60, 35u, 0u);

	blob_ps.header[0x60 / 4] = 42u;
	blob_ps.header[0x80 / 4] = 77u;
	blob_ps.header[0xa0 / 4] = 88u;
	blob_vs.header[0x60 / 4] = 99u;
	blob_gs.header[0x60 / 4] = 111u;

	Check(res.Revalidate(true), "multi-stage graphics revalidation succeeds");
	Check(res.resources[0].gpu_flat_loads.size() == 2u &&
	          res.resources[0].gpu_flat_loads[0].address == base_ps + 0x60 &&
	          res.resources[0].gpu_flat_loads[0].slot == 0u && res.resources[0].gpu_flat_loads[0].count == 1u &&
	          res.resources[0].gpu_flat_loads[1].address == base_ps + 0xa0 &&
	          res.resources[0].gpu_flat_loads[1].slot == 3u && res.resources[0].gpu_flat_loads[1].count == 1u,
	      "stage with FlattenedSrt defers non-CPU Resolve-succeeded and deferred words in self-sized header");
	Check(res.resources[0].flattened_srt[1] == 77u && res.reads.DeferredGpuWords() == 1u,
	      "CPU-consumed address_base Resolve-succeeded flat word updates on CPU and DeferredGpuWords counts deferred only");
	Check(res.resources[1].gpu_flat_loads.empty() && res.resources[1].flattened_srt[0] == 99u,
	      "stage without FlattenedSrt binding stays on CPU even for Resolve-succeeded load in self-sized header");
	Check(res.resources[2].gpu_flat_loads.empty() && res.resources[2].flattened_srt[0] == 111u,
	      "stage with CPU BDA flat consumer stays on CPU even for Resolve-succeeded load in self-sized header");

	blob_ps.header[0x60 / 4] = 55u;
	blob_ps.header[0xa0 / 4] = 66u;
	Check(res.Revalidate(false), "multi-stage graphics revalidation without gpu_flat_loads succeeds");
	Check(res.resources[0].gpu_flat_loads.empty() && res.resources[0].flattened_srt[0] == 55u &&
	          res.resources[0].flattened_srt[3] == 66u && res.reads.DeferredGpuWords() == 0u,
	      "disabling gpu_flat_loads refreshes all slots on CPU");
}

void AroundPagesMarkReads() {
	static GuestWords guest;
	guest.words = {0x11u, 0x22u, 0x33u, 0x44u};
	GuestReadLog log;
	log.Clear();
	RecordAhead(log, guest, {0, 1});
	std::vector<uint64_t> other_page {(guest.Address(0) & ~uint64_t {4095u}) + 4096u};
	log.NoteAroundPages(other_page);
	Check(!log.ReadAroundGpuWrites(), "an unrelated page does not mark reads as around GPU writes");
	std::vector<uint64_t> matching_page {guest.Address(0) & ~uint64_t {4095u}};
	log.NoteAroundPages(matching_page);
	Check(log.ReadAroundGpuWrites(), "a matching backing page marks reads as around GPU writes");
	guest.words[0] = 0x88u;
	Check(!log.StillValid() && log.Stale() == StaleRead::AroundGpuWrite,
	      "a write on a page marked via NoteAroundPages reports AroundGpuWrite");
}

void DeferredHeapRequestStorage() {
	Libs::Graphics::DeferredHeapRequest req;
	const std::array<uint32_t, 6> small_kinds {1u, 2u, 3u, 4u, 5u, 6u};
	req.SetFixedKinds(small_kinds);
	Check(req.extra_kinds.empty() && req.FixedKinds().size() == 6u && req.FixedKinds()[5] == 6u,
	      "DeferredHeapRequest stores up to 6 fixed kinds inline");
	const std::array<uint32_t, 8> large_kinds {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
	req.SetFixedKinds(large_kinds);
	Check(req.FixedKinds().size() == 8u && req.FixedKinds()[7] == 8u,
	      "DeferredHeapRequest spills >6 fixed kinds cleanly");
	req.SetFixedKinds(small_kinds);
	Check(req.extra_kinds.empty() && req.FixedKinds().size() == 6u,
	      "DeferredHeapRequest resets spilled fixed kinds when shrinking back inline");

	IR::DescriptorValue single {.dword_count = 8u};
	single.dwords[0] = 0xdeadbeefu;
	req.SetValues(std::span(&single, 1u));
	Check(req.extra_values.empty() && req.Values().size() == 1u && req.SingleValue() != nullptr &&
	          req.SingleValue()->dwords[0] == 0xdeadbeefu,
	      "DeferredHeapRequest stores single descriptor value inline");
	const std::array<IR::DescriptorValue, 2> pair {single, single};
	req.SetValues(pair);
	Check(req.Values().size() == 2u && req.SingleValue() == nullptr,
	      "DeferredHeapRequest spills multi-descriptor values cleanly");
}

void ExactRayQueryFlatLoadDeferralAndCoalescing() {
	struct alignas(64) Blob {
		std::array<uint32_t, 0x100 / 4> header {};
	};
	static Blob blob;
	blob.header[0x10 / 4] = 10u;
	blob.header[0x24 / 4] = 20u;
	blob.header[0x28 / 4] = 30u;
	blob.header[0x2c / 4] = 40u;
	blob.header[0x30 / 4] = 50u;
	blob.header[0x34 / 4] = 60u;
	const auto base       = reinterpret_cast<uint64_t>(&blob);

	IR::CompiledShaderInfo info;
	info.user_data_base = 0u;
	info.bindings.descriptor_counts[static_cast<size_t>(IR::DescriptorBindingKind::FlattenedSrt)] = 1u;
	info.bindings.ray_query_dword = 0u;
	info.info.self_sized_buffers.push_back({.base_low_register = 0u, .base_high_register = 1u, .written = false});
	info.info.ray_query              = true;
	info.info.ray_query_header_slots = {1u, 2u};
	info.info.ray_query_tlas         = {3u, 4u};
	info.info.ray_query_reach        = {1u, 0u, IR::ShaderInfo::RayQuerySrtVsharp | 6u};

	Libs::Graphics::ProgramResolution res;
	res.Reset();
	res.stages                     = 1u;
	res.stage_infos[0]             = &info;
	res.resources[0].user_data     = {static_cast<uint32_t>(base), static_cast<uint32_t>(base >> 32u)};
	res.resources[0].flattened_srt.assign(16u, 0u);
	res.reads.SetStage(0u);
	res.reads.RecordLoad(base + 0x10, 10u, 0u);
	res.reads.RecordLoad(base + 0x24, 20u, 1u);
	res.reads.RecordLoad(base + 0x28, 30u, 3u);
	res.reads.RecordLoad(base + 0x2c, 40u, 7u);
	res.reads.RecordLoad(base + 0x30, 50u, 10u | IR::UnreadFlatSlotFlag);
	res.reads.RecordLoad(base + 0x34, 60u, 11u);

	blob.header[0x10 / 4] = 101u;
	blob.header[0x24 / 4] = 202u;
	blob.header[0x28 / 4] = 303u;
	blob.header[0x2c / 4] = 404u;
	blob.header[0x30 / 4] = 505u;
	blob.header[0x34 / 4] = 606u;

	Check(res.Revalidate(true), "ray query flat load revalidation succeeds");
	const auto& loads = res.resources[0].gpu_flat_loads;
	Check(loads.size() == 2u &&
	          loads[0].address == base + 0x10 && loads[0].slot == 0u && loads[0].count == 1u &&
	          loads[1].address == base + 0x30 && loads[1].slot == 10u && loads[1].count == 2u,
	      "non-CPU ray query flat slots defer and coalesce contiguous runs");
	Check(res.resources[0].flattened_srt[1] == 202u &&
	          res.resources[0].flattened_srt[3] == 303u &&
	          res.resources[0].flattened_srt[7] == 404u,
	      "ray query header, tlas, and SRT V# flat slots stay on CPU");

	info.info.ray_query_reach = {2u, 0u};
	Check(res.Revalidate(true), "malformed ray_query_reach revalidation succeeds");
	Check(res.resources[0].gpu_flat_loads.empty() &&
	          res.resources[0].flattened_srt[0] == 101u &&
	          res.resources[0].flattened_srt[10] == 505u &&
	          res.resources[0].flattened_srt[11] == 606u,
	      "malformed ray_query_reach falls back conservatively to CPU reads");
}

}

extern "C" int RunKytyAheadRevalidationTest() {
	EmptyLog();
	UnbackedRead();
	EmptyRead();
	EachCause();
	AroundReadThenGpuWrite();
	OtherWordWrite();
	AroundAddressOutsideReads();
	SelfSizedHeaderWords();
	DeferredHeapAcquisition();
	ManyPagesAndGenerationReset();
	MultiStageGraphicsFlatLoadRevalidation();
	AroundPagesMarkReads();
	DeferredHeapRequestStorage();
	ExactRayQueryFlatLoadDeferralAndCoalescing();
	if (g_failures != 0) {
		std::fprintf(stderr, "kyty_shim_ahead_revalidation: %d failures\n", g_failures);
		return 1;
	}
	std::printf("kyty_shim_ahead_revalidation: ok\n");
	return 0;
}
