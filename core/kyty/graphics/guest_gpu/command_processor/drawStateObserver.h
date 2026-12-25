#ifndef GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_DRAW_STATE_OBSERVER_H
#define GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_DRAW_STATE_OBSERVER_H

#include "graphics/guest_gpu/pm4.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

namespace Detail {

[[nodiscard]] constexpr bool ShFreeOffset(uint32_t offset) noexcept {
	return (offset >= 0x0cu && offset <= 0x2bu) || (offset >= 0x8cu && offset <= 0xabu) ||
	       (offset >= 0x10cu && offset <= 0x12bu) || offset >= 0x200u;
}

constexpr auto MakeShFreeLut() {
	std::array<uint8_t, Pm4::SH_NUM> lut {};
	for (uint32_t i = 0; i < Pm4::SH_NUM; ++i) {
		lut[i] = ShFreeOffset(i) ? 1u : 0u;
	}
	return lut;
}

inline constexpr auto kShFreeLut = MakeShFreeLut();

[[nodiscard]] constexpr bool UcFreeOffset(uint32_t offset) noexcept {
	return offset == Pm4::GE_INDX_OFFSET || offset == Pm4::VGT_OBJECT_ID;
}

}

class DrawStateObserver {
public:
	[[nodiscard]] bool LastClean() const noexcept { return m_last_clean; }

	void Invalidate() noexcept {
		m_generation += uint64_t {1} << 32u;
		if (m_generation == 0) [[unlikely]] {
			ResetGenerationSlow();
		}
		m_chain = false;
		m_last_clean = false;
		Dirty(0x03000000u | 0xffdu);
		m_dirty = true;
	}

	void ObservePacket(uint32_t opcode, const uint32_t* packet, uint32_t packet_dw, bool predicated_skip) noexcept {
		if (predicated_skip) {
			m_last_clean = false;
			Dirty(0x03000000u | 0xfffu);
			return;
		}
		switch (opcode) {
			case Pm4::IT_DRAW_INDEX_INDIRECT:
			case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI:
			case Pm4::IT_DRAW_INDEX_2:
			case Pm4::IT_DRAW_INDEX_OFFSET_2:
			case Pm4::IT_DRAW_INDEX_AUTO:
				m_last_clean = m_chain && !m_dirty;
				if (m_log_enabled) [[unlikely]] {
					CountDrawSlow(m_last_clean);
				}
				m_chain = true;
				m_dirty = false;
				return;
			case Pm4::IT_SET_CONTEXT_REG:
				if (packet_dw > 2u) {
					WriteCxRange(packet[1], packet + 2, packet_dw - 2u);
				}
				return;
			case Pm4::IT_SET_SH_REG:
				if (packet_dw > 2u) {
					WriteShRange(packet[1], packet + 2, packet_dw - 2u);
				}
				return;
			case Pm4::IT_SET_UCONFIG_REG:
			case Pm4::IT_SET_UCONFIG_REG_INDEX:
				if (packet_dw > 2u) {
					WriteUcRange(packet[1], packet + 2, packet_dw - 2u);
				}
				return;
			case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
			case Pm4::IT_SET_SH_REG_INDIRECT:
			case Pm4::IT_SET_UCONFIG_REG_INDIRECT:
				return;
			case Pm4::IT_CLEAR_STATE: Invalidate(); return;
			case Pm4::IT_INDEX_BASE:
			case Pm4::IT_INDEX_BUFFER_SIZE:
			case Pm4::IT_INDEX_TYPE:
			case Pm4::IT_DISPATCH_DIRECT:
			case Pm4::IT_DISPATCH_INDIRECT:
			case Pm4::IT_SET_BASE: return;
			case Pm4::IT_NOP:
				if (const auto r = KYTY_PM4_R(packet[0]);
				    r == Pm4::R_CONTEXT_STATE || r == Pm4::R_DISPATCH_RESET)
					Invalidate();
				return;
			case Pm4::IT_NUM_INSTANCES:
			case Pm4::IT_ACQUIRE_MEM:
			case Pm4::IT_RELEASE_MEM:
			case Pm4::IT_WAIT_REG_MEM:
			case Pm4::IT_WAIT_REG_MEM_64:
			case Pm4::IT_EVENT_WRITE:
			case Pm4::IT_WRITE_DATA:
			case Pm4::IT_PFP_SYNC_ME:
			case Pm4::IT_PRIME_UTCL2:
			case Pm4::IT_INDIRECT_BUFFER:
			case Pm4::IT_COPY_DATA:
			case Pm4::IT_DMA_DATA: return;
			default:
				m_chain = false;
				m_last_clean = false;
				Dirty(0x03000000u | opcode);
				return;
		}
	}

	void WriteRegister(uint32_t space, uint32_t raw_offset, uint32_t value) noexcept {
		if (space == 0u) {
			WriteCx(raw_offset, value);
		} else if (space == 1u) {
			WriteSh(raw_offset, value);
		} else {
			WriteUc(raw_offset, value);
		}
	}

private:
	template <uint32_t Space, size_t N>
	void WriteSingle(std::array<uint64_t, N>& values, uint32_t raw_offset, uint32_t value) noexcept {
		const uint32_t offset = raw_offset & 0xffffu;
		if (offset >= N) {
			Dirty((Space << 24u) | offset);
			return;
		}
		if constexpr (Space == 1u) {
			if (!m_dirty && Detail::kShFreeLut[offset] != 0u) {
				return;
			}
		} else if constexpr (Space == 2u) {
			if (!m_dirty && Detail::UcFreeOffset(offset)) {
				return;
			}
		}
		const uint64_t entry = m_generation | value;
		if (m_dirty) {
			values[offset] = entry;
			return;
		}
		if (values[offset] != entry) {
			values[offset] = entry;
			Dirty((Space << 24u) | offset);
		}
	}

	template <uint32_t Space, size_t N>
	void WriteRange(std::array<uint64_t, N>& values, uint32_t raw_base, const uint32_t* src,
	                uint32_t count) noexcept {
		const uint32_t base = raw_base & 0xffffu;
		if (count <= N && base <= N - count) {
			const uint64_t gen = m_generation;
			uint32_t       k   = 0;
			if (!m_dirty) {
				for (; k < count; ++k) {
					const uint32_t idx = base + k;
					if constexpr (Space == 1u) {
						if (Detail::kShFreeLut[idx] != 0u) {
							continue;
						}
					} else if constexpr (Space == 2u) {
						if (Detail::UcFreeOffset(idx)) {
							continue;
						}
					}
					const uint64_t entry = gen | src[k];
					if (values[idx] != entry) {
						values[idx] = entry;
						m_first_cause = (Space << 24u) | idx;
						m_dirty       = true;
						++k;
						break;
					}
				}
			}
			for (; k < count; ++k) {
				values[base + k] = gen | src[k];
			}
			return;
		}
		for (uint32_t k = 0; k < count; ++k) {
			WriteSingle<Space>(values, raw_base + k, src[k]);
		}
	}

	void WriteCx(uint32_t raw_offset, uint32_t value) noexcept { WriteSingle<0u>(m_cx, raw_offset, value); }
	void WriteSh(uint32_t raw_offset, uint32_t value) noexcept { WriteSingle<1u>(m_sh, raw_offset, value); }
	void WriteUc(uint32_t raw_offset, uint32_t value) noexcept { WriteSingle<2u>(m_uc, raw_offset, value); }

	void WriteCxRange(uint32_t raw_base, const uint32_t* src, uint32_t count) noexcept {
		WriteRange<0u>(m_cx, raw_base, src, count);
	}
	void WriteShRange(uint32_t raw_base, const uint32_t* src, uint32_t count) noexcept {
		WriteRange<1u>(m_sh, raw_base, src, count);
	}
	void WriteUcRange(uint32_t raw_base, const uint32_t* src, uint32_t count) noexcept {
		WriteRange<2u>(m_uc, raw_base, src, count);
	}

	void Dirty(uint32_t cause) noexcept {
		if (!m_dirty) m_first_cause = cause;
		m_dirty = true;
	}

	[[gnu::noinline]] void ResetGenerationSlow() noexcept {
		m_cx.fill(0);
		m_sh.fill(0);
		m_uc.fill(0);
		m_generation = uint64_t {1} << 32u;
	}

	[[nodiscard]] static bool LogEnabled() noexcept {
		static const bool on = std::getenv("KYTY_CX_OBSERVER") != nullptr;
		return on;
	}

	[[gnu::noinline]] void CountDrawSlow(bool clean) {
		if (!m_why) {
			m_why = std::make_unique<std::unordered_map<uint32_t, uint64_t>>();
		}
		++(*m_why)[clean ? 0xfffffffeu : m_chain ? m_first_cause : 0xffffffffu];
		if (++m_draws % 200000 == 0) {
			std::vector<std::pair<uint64_t, uint32_t>> rows;
			for (const auto& [cause, n]: *m_why) rows.push_back({n, cause});
			std::ranges::sort(rows, std::greater<> {});
			std::printf("Observer: %llu draws\n", static_cast<unsigned long long>(m_draws));
			for (size_t i = 0; i < rows.size() && i < 14; ++i)
				std::printf("Observer:   cause %08x (%s %u): %llu\n", rows[i].second,
				            rows[i].second == 0xfffffffeu ? "clean" : rows[i].second == 0xffffffffu ? "no chain"
				            : (rows[i].second >> 24) == 0 ? "cx reg" : (rows[i].second >> 24) == 1 ? "sh reg"
				            : (rows[i].second >> 24) == 2 ? "uc reg" : "opcode",
				            rows[i].second & 0xffffff, static_cast<unsigned long long>(rows[i].first));
			std::fflush(stdout);
		}
	}

	std::unique_ptr<std::unordered_map<uint32_t, uint64_t>> m_why;
	uint64_t                                                m_draws       = 0;
	uint32_t                                                m_first_cause = 0;
	std::array<uint64_t, Pm4::CX_NUM>                       m_cx {};
	std::array<uint64_t, Pm4::SH_NUM>                       m_sh {};
	std::array<uint64_t, Pm4::UC_NUM>                       m_uc {};
	uint64_t                                                m_generation  = uint64_t {1} << 32u;
	bool                                                    m_chain       = false;
	bool                                                    m_dirty       = true;
	bool                                                    m_last_clean  = false;
	bool                                                    m_log_enabled = LogEnabled();
};

}

#endif
