#include "graphics/guest_gpu/command_processor/submitScan.h"

#include "common/fallback.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/command_processor/pm4Dispatch.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>

namespace Libs::Graphics {

namespace {

constexpr uint32_t MaxDepth        = 4;
constexpr uint64_t BudgetDw        = uint64_t {1} << 22u;
constexpr size_t   MaxKeepDwords   = 262144;

struct RawDwordBuffer {
	std::unique_ptr<uint32_t[]> data;
	size_t                      capacity = 0;

	uint32_t* Ensure(size_t count) {
		if (count > capacity) {
			const size_t new_cap = std::max(count, std::max<size_t>(256, capacity * 2));
			data.reset(new uint32_t[new_cap]);
			capacity = new_cap;
		}
		return data.get();
	}

	void Trim(size_t max_keep) {
		if (capacity > max_keep) {
			data.reset();
			capacity = 0;
		}
	}
};

struct ScanScratch {
	std::array<RawDwordBuffer, MaxDepth + 1> chained;
	std::array<RawDwordBuffer, MaxDepth + 1> indirect;
	RawDwordBuffer                           registers;
	bool                                     in_use = false;

	void Trim(size_t max_keep) {
		for (auto& buffer: chained) buffer.Trim(max_keep);
		for (auto& buffer: indirect) buffer.Trim(max_keep);
		registers.Trim(max_keep);
	}
};

struct ScanScratchGuard {
	ScanScratch* scratch = nullptr;
	bool         pooled  = false;

	~ScanScratchGuard() {
		if (pooled && scratch != nullptr) {
			scratch->Trim(MaxKeepDwords);
			scratch->in_use = false;
		}
	}
};

class Scan {
public:
	Scan(CommandProcessor& shadow, const RenderContext& renderer, SubmitScanSink& sink,
	     ScanScratch& scratch)
	    : m_shadow(shadow), m_renderer(renderer), m_sink(sink), m_scratch(scratch) {}

	void Walk(std::span<const uint32_t> commands, uint32_t depth) {
		auto& chained = m_scratch.chained[depth];
		bool  copied  = depth != 0;
		for (size_t position = 0; position < commands.size() && Running();) {
			const uint32_t header = commands[position];
			if (header == 0x80000000u || Pm4::PacketSizeDw(header) == 1u) {
				if (m_budget == 0) {
					Stop(SubmitScanEnd::Budget);
					return;
				}
				m_budget--;
				position++;
				continue;
			}
			if ((header >> 30u) != 3u) {
				Stop(SubmitScanEnd::Malformed);
				return;
			}
			const uint32_t length = KYTY_PM4_LEN(header);
			if (length > commands.size() - position) {
				Stop(SubmitScanEnd::Malformed);
				return;
			}
			if (length > m_budget) {
				Stop(SubmitScanEnd::Budget);
				return;
			}
			m_budget -= length;
			const auto     body   = commands.subspan(position + 1, length - 1);
			const uint32_t opcode = (header >> 8u) & 0xffu;
			position += length;
			if (opcode == Pm4::IT_REWIND) {
				if (copied || body.size() != 1 ||
				    (std::atomic_ref<const uint32_t>(body[0]).load(std::memory_order_acquire) & ~0x01000000u) !=
				        0x80000000u) {
					Stop(SubmitScanEnd::Rewind);
					return;
				}
				continue;
			}
			if (opcode != Pm4::IT_INDIRECT_BUFFER) {
				Packet(header, opcode, body);
				continue;
			}
			if (body.size() == 13) {
				if ((body[0] & 0x3u) == 2u && depth < MaxDepth) {
					WalkIndirect(body.subspan(10), depth + 1);
				}
				commands = Buffer(body.subspan(7), chained);
				position = 0;
				copied = true;
				continue;
			}
			if (body.size() != 3) {
				Stop(SubmitScanEnd::Malformed);
				return;
			}
			if ((body[2] & (1u << 20u)) != 0) {
				commands = Buffer(body, chained);
				position = 0;
				copied = true;
			} else if (depth < MaxDepth) {
				WalkIndirect(body, depth + 1);
			}
		}
	}

	[[nodiscard]] SubmitScanResult Result() const { return m_result; }
	void                           Stop(SubmitScanEnd end) {
		if (m_result.end == SubmitScanEnd::Complete) m_result.end = end;
	}

private:
	[[nodiscard]] bool Running() const { return m_result.end == SubmitScanEnd::Complete; }

	void WalkIndirect(std::span<const uint32_t> body, uint32_t depth) {
		Walk(Buffer(body, m_scratch.indirect[depth]), depth);
	}

	[[nodiscard]] std::span<const uint32_t> Buffer(std::span<const uint32_t> body, RawDwordBuffer& words) {
		const uint64_t address = (body[0] & ~0x3u) | (static_cast<uint64_t>(body[1]) << 32u);
		const uint32_t dwords  = body[2] & 0xfffffu;
		if (address == 0 || dwords == 0) return {};
		if (dwords > m_budget) {
			Stop(SubmitScanEnd::Budget);
			return {};
		}
		const uint64_t bytes = uint64_t {dwords} * sizeof(uint32_t);
		const auto cpu_visible = [&] {
			return !LibKernel::Memory::MayFaultOnGpuRead(address, bytes) &&
			       !LibKernel::Memory::TextureGpuModified(address, bytes);
		};
		if (!m_renderer.IsMapped(address, bytes) || !cpu_visible()) {
			Stop(SubmitScanEnd::Unreadable);
			return {};
		}
		uint32_t* dst = words.Ensure(dwords);
		if (!LibKernel::Memory::TryReadBacking(address, dst, bytes) || !cpu_visible()) {
			Stop(SubmitScanEnd::Unreadable);
			return {};
		}
		return {dst, dwords};
	}

	void ApplyIndirectRegisters(uint32_t header, std::span<const uint32_t> body, cp_op_parser_func_t handler) {
		if (body.size() != 4) {
			Stop(SubmitScanEnd::Unreadable);
			return;
		}
		const uint32_t count = body[3] & 0x3fffu;
		if (count == 0) {
			return;
		}
		const uint64_t address     = (body[0] & 0xfffffffcu) | (static_cast<uint64_t>(body[1]) << 32u);
		const bool     interleaved = (body[2] & Pm4::LOAD_REG_INDEX_OFFSET_AND_DATA) != 0u;
		const uint32_t dwords      = count * (interleaved ? 2u : 1u);
		if (dwords > m_budget) {
			Stop(SubmitScanEnd::Budget);
			return;
		}
		m_budget -= dwords;
		const uint64_t bytes       = uint64_t {dwords} * sizeof(uint32_t);
		const auto     cpu_visible = [&] {
			return !LibKernel::Memory::MayFaultOnGpuRead(address, bytes) &&
			       !LibKernel::Memory::TextureGpuModified(address, bytes);
		};
		if (address == 0 || !m_renderer.IsMapped(address, bytes) || !cpu_visible()) {
			Stop(SubmitScanEnd::Unreadable);
			return;
		}
		uint32_t* dst = m_scratch.registers.Ensure(dwords);
		if (!LibKernel::Memory::TryReadBacking(address, dst, bytes) || !cpu_visible()) {
			Stop(SubmitScanEnd::Unreadable);
			return;
		}
		const auto                  ptr = reinterpret_cast<uintptr_t>(dst);
		const std::array<uint32_t, 4> patched {static_cast<uint32_t>(ptr), static_cast<uint32_t>(ptr >> 32u), body[2],
		                                       body[3]};
		Apply(header, patched, handler);
	}

	void Apply(uint32_t header, std::span<const uint32_t> body, cp_op_parser_func_t handler) {
		const auto size = static_cast<uint32_t>(body.size() + 1);
		(void)handler(m_shadow, header & ~1u, body.data(), size, size);
	}

	void Packet(uint32_t header, uint32_t opcode, std::span<const uint32_t> body) {
		if (body.empty()) return;
		switch (opcode) {
			case Pm4::IT_SET_CONTEXT_REG:
			case Pm4::IT_SET_SH_REG:
			case Pm4::IT_CLEAR_STATE:
			case Pm4::IT_SET_BASE: Apply(header, body, g_cp_op_func[opcode]); break;
			case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
			case Pm4::IT_SET_SH_REG_INDIRECT:
			case Pm4::IT_SET_UCONFIG_REG_INDIRECT:
				ApplyIndirectRegisters(header, body, g_cp_op_func[opcode]);
				break;
			case Pm4::IT_SET_UCONFIG_REG:
			case Pm4::IT_SET_UCONFIG_REG_INDEX:
				if (body[0] == Pm4::SQ_THREAD_TRACE_USERDATA_2) {
					if ((KYTY_PM4_R(header) == 1u || m_shadow.IsAsyncComputeQueue()) && body.size() >= 2 &&
					    (body[1] & 0xff000000u) == Pm4::USERDATA_TAG_RESET_QUEUE) {
						m_shadow.ResetQueue(body[1]);
					}
				} else if (KYTY_PM4_R(header) == 0u) {
					Apply(header, body, g_cp_op_func[opcode]);
				}
				break;
			case Pm4::IT_NOP:
				if (KYTY_PM4_R(header) == Pm4::R_CONTEXT_STATE) {
					Apply(header, body, g_cp_op_custom_func[Pm4::R_CONTEXT_STATE]);
				}
				break;
			case Pm4::IT_DRAW_INDEX_2:
			case Pm4::IT_DRAW_INDEX_OFFSET_2:
			case Pm4::IT_DRAW_INDEX_MULTI_INST:
			case Pm4::IT_DRAW_INDEX_AUTO:
				m_result.draws++;
				m_sink.Draw(m_shadow, nullptr);
				break;
			case Pm4::IT_DRAW_INDIRECT:
			case Pm4::IT_DRAW_INDEX_INDIRECT:
				if (body.size() >= 4 && (header == 0xc0032400u || header == 0xc0032500u)) {
					const bool                  indexed = header == 0xc0032500u;
					const IndirectDrawRegisters registers {
					    body[1] & 0xffffu, body[2] & 0xffffu,
					    indexed && (body[2] & (1u << 28u)) != 0 ? body[1] >> 16u : Pm4::SH_NOP, Pm4::SH_NOP};
					m_result.draws++;
					m_sink.Draw(m_shadow, &registers);
				}
				break;
			case Pm4::IT_DRAW_INDIRECT_MULTI:
			case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI:
				if (body.size() >= 9 && (header == 0xc0082c00u || header == 0xc0083800u)) {
					const bool                  indexed = header == 0xc0083800u;
					const IndirectDrawRegisters registers {
					    body[1] & 0xffffu, body[2] & 0xffffu,
					    indexed && (body[3] & (1u << 28u)) != 0 ? body[1] >> 16u : Pm4::SH_NOP,
					    (body[3] >> 31u) != 0 ? body[3] & 0xffffu : Pm4::SH_NOP};
					m_result.draws++;
					m_sink.Draw(m_shadow, &registers);
				}
				break;
			case Pm4::IT_DISPATCH_DIRECT:
				if (body.size() == 4) {
					SubmitScanDispatch dispatch {.thread_groups = {body[0], body[1], body[2]}, .mode = body[3]};
					Dispatch(dispatch);
				}
				break;
			case Pm4::IT_DISPATCH_INDIRECT:
				if (header == 0xc0021600u && body.size() == 3) {
					Dispatch({.mode      = body[2],
					          .args_addr = body[0] | (static_cast<uint64_t>(body[1]) << 32u),
					          .indirect  = true});
				} else if (header == 0xc0011600u && body.size() == 2) {
					const auto base = m_shadow.GetDispatchIndirectArgsBaseAddress();
					if (base != 0) Dispatch({.mode = body[1], .args_addr = base + body[0], .indirect = true});
				}
				break;
			default: break;
		}
	}

	void Dispatch(const SubmitScanDispatch& dispatch) {
		if (dispatch.indirect && (dispatch.args_addr == 0 || (dispatch.args_addr & 3u) != 0)) return;
		m_shadow.GetShCtx().SetCsWaveSize(Pm4::ComputeWaveSize(dispatch.mode));
		m_result.dispatches++;
		m_sink.Dispatch(m_shadow, dispatch);
	}

	CommandProcessor&    m_shadow;
	const RenderContext& m_renderer;
	SubmitScanSink&      m_sink;
	ScanScratch&         m_scratch;
	SubmitScanResult     m_result;
	uint64_t             m_budget = BudgetDw;
};

}

SubmitScanResult ScanSubmission(std::span<const uint32_t> commands, CommandProcessor& shadow,
                                const RenderContext& renderer, SubmitScanSink& sink) {
	static thread_local ScanScratch tls_scratch;
	ScanScratch                     fallback;
	const bool                      pooled = !tls_scratch.in_use;
	if (pooled) {
		tls_scratch.in_use = true;
	}
	ScanScratch&     scratch = pooled ? tls_scratch : fallback;
	ScanScratchGuard guard {&scratch, pooled};
	Scan             scan(shadow, renderer, sink, scratch);
	if (!Common::Fallback::Run("submission scan stopped: the shadow command processor refused a packet",
	                           "ScanSubmission", 0, 0, true, [&] { scan.Walk(commands, 0); })) {
		scan.Stop(SubmitScanEnd::Error);
		shadow.Reset();
	}
	return scan.Result();
}

}
