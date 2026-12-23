#pragma once

#include <cstdint>
#include <mutex>
#include <vector>

namespace Libs::Graphics {

class MirrorWindowTable {
public:
	static constexpr uint32_t WindowBits = 24;
	static constexpr uint64_t WindowSize = uint64_t{1} << WindowBits;

	struct Move {
		uint32_t window = 0;
		uint32_t from   = 0;
		uint32_t to     = 0;
	};

	MirrorWindowTable(uint64_t span, uint64_t capacity);
	[[nodiscard]] bool Map(uint64_t relative, uint64_t size, bool pin = false, std::vector<Move>* moves = nullptr);
	void Free(uint64_t relative);
	[[nodiscard]] uint64_t Offset(uint64_t relative) const noexcept;
	[[nodiscard]] uint64_t GuestOffset(uint64_t offset) const noexcept;
	[[nodiscard]] bool Pinned(uint64_t relative) const noexcept;

private:
	[[nodiscard]] bool Place(uint32_t first, uint32_t count, uint64_t low, uint64_t size);
	[[nodiscard]] bool Relocate(uint32_t first, uint32_t count, uint64_t low, uint64_t size, std::vector<Move>* moves);

	uint64_t m_span;
	uint64_t m_capacity;
	std::vector<uint32_t> m_windows;
	std::vector<uint32_t> m_guest_windows;
	std::vector<uint8_t> m_pinned;
	uint32_t m_free_slots = 0;
	uint32_t m_first_free_hint = 0;
	std::mutex m_mutex;
};

}
