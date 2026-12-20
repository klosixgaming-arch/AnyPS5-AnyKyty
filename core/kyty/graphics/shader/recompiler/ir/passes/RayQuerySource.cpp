#include "graphics/shader/recompiler/ir/passes/RayQuerySource.h"

#include "graphics/shader/recompiler/ir/RayQuery.h"
#include "graphics/shader/recompiler/ir/RayQueryHeaderProgram.h"

#include <algorithm>
#include <array>
#include <bit>
#include <compare>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {

namespace {

[[nodiscard]] constexpr uint64_t Mix64(uint64_t x) noexcept {
	x += 0x9e3779b97f4a7c15ull;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
	return x ^ (x >> 31);
}

[[nodiscard]] inline uint64_t HashCombine(uint64_t h, uint64_t v) noexcept {
	return Mix64(h ^ Mix64(v));
}

template <class T>
struct FlatPtrHash {
	[[nodiscard]] size_t operator()(const T* p) const noexcept {
		return static_cast<size_t>(Mix64(reinterpret_cast<uintptr_t>(p)));
	}
};

struct FlatU32Hash {
	[[nodiscard]] size_t operator()(uint32_t v) const noexcept {
		return static_cast<size_t>(Mix64(v));
	}
};

template <class K1, class K2>
struct FlatPairPtrHash {
	[[nodiscard]] size_t operator()(const std::pair<K1, K2>& p) const noexcept {
		return static_cast<size_t>(HashCombine(Mix64(reinterpret_cast<uintptr_t>(p.first)),
		                                       reinterpret_cast<uintptr_t>(p.second)));
	}
};

struct FlatTriplePtrHash {
	[[nodiscard]] size_t operator()(const std::array<const Block*, 3>& t) const noexcept {
		uint64_t h = Mix64(reinterpret_cast<uintptr_t>(t[0]));
		h          = HashCombine(h, reinterpret_cast<uintptr_t>(t[1]));
		return static_cast<size_t>(HashCombine(h, reinterpret_cast<uintptr_t>(t[2])));
	}
};

template <class K, class Hash, class Eq, size_t InlineCap = 8>
class FlatOpenSet {
	struct Slot {
		K       key {};
		uint8_t state = 0;
	};

public:
	[[nodiscard]] bool   Empty() const noexcept { return m_count == 0; }
	[[nodiscard]] size_t Size() const noexcept { return m_count; }

	[[nodiscard]] bool Contains(const K& key) const noexcept {
		if (m_table.empty()) {
			for (size_t i = 0; i < m_inline_size; ++i) {
				if (Eq {}(m_inline[i], key)) return true;
			}
			return false;
		}
		return FindSlot(key) != npos;
	}

	bool Insert(const K& key) {
		if (m_table.empty()) {
			for (size_t i = 0; i < m_inline_size; ++i) {
				if (Eq {}(m_inline[i], key)) return false;
			}
			if (m_inline_size < InlineCap) {
				m_inline[m_inline_size++] = key;
				++m_count;
				return true;
			}
			Spill((InlineCap < 8 ? 16 : InlineCap * 4));
		}
		if ((m_count + m_tombs + 1) * 10 >= m_table.size() * 7) Rehash(m_table.size() * 2);
		const size_t mask  = m_table.size() - 1;
		size_t       idx   = Hash {}(key)&mask;
		size_t       first = npos;
		while (true) {
			auto& s = m_table[idx];
			if (s.state == 0) {
				const size_t dst = first != npos ? first : idx;
				if (first != npos) --m_tombs;
				m_table[dst].key   = key;
				m_table[dst].state = 1;
				++m_count;
				return true;
			}
			if (s.state == 1 && Eq {}(s.key, key)) return false;
			if (s.state == 2 && first == npos) first = idx;
			idx = (idx + 1) & mask;
		}
	}

	void Erase(const K& key) noexcept {
		if (m_table.empty()) {
			for (size_t i = 0; i < m_inline_size; ++i) {
				if (Eq {}(m_inline[i], key)) {
					m_inline[i] = m_inline[--m_inline_size];
					--m_count;
					return;
				}
			}
			return;
		}
		const size_t idx = FindSlot(key);
		if (idx == npos) return;
		m_table[idx].state = 2;
		--m_count;
		++m_tombs;
	}

private:
	static constexpr size_t npos = ~size_t {0};

	[[nodiscard]] size_t FindSlot(const K& key) const noexcept {
		const size_t mask = m_table.size() - 1;
		size_t       idx  = Hash {}(key)&mask;
		while (true) {
			const auto& s = m_table[idx];
			if (s.state == 0) return npos;
			if (s.state == 1 && Eq {}(s.key, key)) return idx;
			idx = (idx + 1) & mask;
		}
	}

	void Spill(size_t cap) {
		m_table.assign(cap, Slot {});
		m_count = 0;
		m_tombs = 0;
		for (size_t i = 0; i < m_inline_size; ++i) InsertTableOnly(m_inline[i]);
		m_inline_size = 0;
	}

	void Rehash(size_t cap) {
		auto old = std::move(m_table);
		m_table.assign(cap, Slot {});
		m_count = 0;
		m_tombs = 0;
		for (auto& s: old) {
			if (s.state == 1) InsertTableOnly(s.key);
		}
	}

	void InsertTableOnly(const K& key) noexcept {
		const size_t mask = m_table.size() - 1;
		size_t       idx  = Hash {}(key)&mask;
		while (m_table[idx].state == 1) idx = (idx + 1) & mask;
		m_table[idx].key   = key;
		m_table[idx].state = 1;
		++m_count;
	}

	std::array<K, InlineCap> m_inline {};
	size_t                   m_inline_size = 0;
	std::vector<Slot>        m_table;
	size_t                   m_count = 0;
	size_t                   m_tombs = 0;
};

template <class K, class V, class Hash, class Eq, size_t InlineCap = 8>
class FlatOpenMap {
	struct Slot {
		K       key {};
		V       value {};
		uint8_t state = 0;
	};

public:
	void Reserve(size_t expected) {
		if (expected <= InlineCap) return;
		size_t cap = 16;
		while (cap * 7 < expected * 10) cap *= 2;
		if (m_table.empty()) {
			m_table.resize(cap);
			for (size_t i = 0; i < m_inline_size; ++i) {
				MoveIntoTable(m_table, std::move(m_inline[i].key), std::move(m_inline[i].value));
			}
			m_inline_size = 0;
		} else if (cap > m_table.size()) {
			Rehash(cap);
		}
	}

	[[nodiscard]] const V* Find(const K& key) const noexcept {
		if (m_table.empty()) {
			for (size_t i = 0; i < m_inline_size; ++i) {
				if (Eq {}(m_inline[i].key, key)) return &m_inline[i].value;
			}
			return nullptr;
		}
		const size_t idx = FindSlot(key);
		return idx == npos ? nullptr : &m_table[idx].value;
	}

	[[nodiscard]] V* Find(const K& key) noexcept {
		if (m_table.empty()) {
			for (size_t i = 0; i < m_inline_size; ++i) {
				if (Eq {}(m_inline[i].key, key)) return &m_inline[i].value;
			}
			return nullptr;
		}
		const size_t idx = FindSlot(key);
		return idx == npos ? nullptr : &m_table[idx].value;
	}

	template <class... Args>
	std::pair<V*, bool> TryEmplace(const K& key, Args&&... args) {
		if (m_table.empty()) {
			for (size_t i = 0; i < m_inline_size; ++i) {
				if (Eq {}(m_inline[i].key, key)) return {&m_inline[i].value, false};
			}
			if (m_inline_size < InlineCap) {
				auto& slot = m_inline[m_inline_size++];
				slot.key   = key;
				slot.value = V(std::forward<Args>(args)...);
				++m_count;
				return {&slot.value, true};
			}
			Reserve(InlineCap + 1);
		}
		if ((m_count + 1) * 10 >= m_table.size() * 7) Rehash(m_table.size() * 2);
		const size_t mask = m_table.size() - 1;
		size_t       idx  = Hash {}(key)&mask;
		while (true) {
			auto& s = m_table[idx];
			if (s.state == 0) {
				s.key   = key;
				s.value = V(std::forward<Args>(args)...);
				s.state = 1;
				++m_count;
				return {&s.value, true};
			}
			if (Eq {}(s.key, key)) return {&s.value, false};
			idx = (idx + 1) & mask;
		}
	}

	V& operator[](const K& key) { return *TryEmplace(key).first; }

private:
	struct InlineSlot {
		K key {};
		V value {};
	};
	static constexpr size_t npos = ~size_t {0};

	[[nodiscard]] size_t FindSlot(const K& key) const noexcept {
		const size_t mask = m_table.size() - 1;
		size_t       idx  = Hash {}(key)&mask;
		while (true) {
			const auto& s = m_table[idx];
			if (s.state == 0) return npos;
			if (Eq {}(s.key, key)) return idx;
			idx = (idx + 1) & mask;
		}
	}

	static void MoveIntoTable(std::vector<Slot>& table, K&& key, V&& value) {
		const size_t mask = table.size() - 1;
		size_t       idx  = Hash {}(key)&mask;
		while (table[idx].state != 0) idx = (idx + 1) & mask;
		table[idx].key   = std::move(key);
		table[idx].value = std::move(value);
		table[idx].state = 1;
	}

	void Rehash(size_t cap) {
		std::vector<Slot> next(cap);
		for (auto& s: m_table) {
			if (s.state != 0) MoveIntoTable(next, std::move(s.key), std::move(s.value));
		}
		m_table = std::move(next);
	}

	std::array<InlineSlot, (InlineCap > 0 ? InlineCap : 1)> m_inline {};
	size_t                                                  m_inline_size = 0;
	std::vector<Slot>                                       m_table;
	size_t                                                  m_count = 0;
};

template <class T, size_t InlineCap = 8>
using SmallPtrSet = FlatOpenSet<T, FlatPtrHash<std::remove_pointer_t<T>>, std::equal_to<T>, InlineCap>;

template <size_t InlineCap = 8>
using SmallU32Set = FlatOpenSet<uint32_t, FlatU32Hash, std::equal_to<uint32_t>, InlineCap>;

template <class K, class V, size_t InlineCap = 8>
using FlatPtrMap = FlatOpenMap<K, V, FlatPtrHash<std::remove_pointer_t<K>>, std::equal_to<K>, InlineCap>;

template <class K1, class K2, class V, size_t InlineCap = 4>
using FlatPairMap = FlatOpenMap<std::pair<K1, K2>, V, FlatPairPtrHash<K1, K2>, std::equal_to<std::pair<K1, K2>>, InlineCap>;

template <class V, size_t InlineCap = 8>
using FlatU32Map = FlatOpenMap<uint32_t, V, FlatU32Hash, std::equal_to<uint32_t>, InlineCap>;

using FlatDeadMap = FlatOpenMap<std::array<const Block*, 3>, bool, FlatTriplePtrHash, std::equal_to<std::array<const Block*, 3>>, 8>;

constexpr size_t   MaxChoices    = 16;
constexpr size_t   MaxHypotheses = 8;
constexpr uint64_t Literal       = 1ull << 63;
constexpr uint64_t Zext          = 0x10000;
constexpr uint64_t Base48        = 0x10001;
constexpr uint64_t DwordBase     = 0x10002;
constexpr uint64_t BufferRecord  = 0x10003;
constexpr uint64_t ScalarBuffer  = 0x10004;
constexpr uint32_t None          = 0xffffffffu;
constexpr uint32_t One           = 0xfffffffeu;

template <size_t InlineCap = 16>
class SmallU32Vec {
public:
	SmallU32Vec() = default;
	SmallU32Vec(std::initializer_list<uint32_t> init) {
		if (init.size() <= InlineCap) {
			for (uint32_t v: init) m_inline[m_size++] = v;
		} else {
			m_spill.assign(init.begin(), init.end());
		}
	}

	[[nodiscard]] bool            empty() const noexcept { return size() == 0; }
	[[nodiscard]] size_t          size() const noexcept { return m_spill.empty() ? m_size : m_spill.size(); }
	[[nodiscard]] const uint32_t* data() const noexcept { return m_spill.empty() ? m_inline.data() : m_spill.data(); }
	[[nodiscard]] uint32_t*       data() noexcept { return m_spill.empty() ? m_inline.data() : m_spill.data(); }
	[[nodiscard]] const uint32_t* begin() const noexcept { return data(); }
	[[nodiscard]] const uint32_t* end() const noexcept { return data() + size(); }
	[[nodiscard]] uint32_t*       begin() noexcept { return data(); }
	[[nodiscard]] uint32_t*       end() noexcept { return data() + size(); }
	[[nodiscard]] uint32_t        front() const noexcept { return data()[0]; }
	[[nodiscard]] uint32_t        back() const noexcept { return data()[size() - 1]; }
	[[nodiscard]] uint32_t&       operator[](size_t i) noexcept { return data()[i]; }
	[[nodiscard]] const uint32_t& operator[](size_t i) const noexcept { return data()[i]; }

	void push_back(uint32_t v) {
		if (m_spill.empty()) {
			if (m_size < InlineCap) {
				m_inline[m_size++] = v;
				return;
			}
			m_spill.assign(m_inline.begin(), m_inline.begin() + m_size);
			m_size = 0;
		}
		m_spill.push_back(v);
	}

	void emplace_back(uint32_t v) { push_back(v); }

	void resize(size_t n) {
		if (!m_spill.empty()) {
			if (n <= InlineCap) {
				std::copy_n(m_spill.data(), n, m_inline.data());
				m_size = static_cast<uint32_t>(n);
				m_spill.clear();
				return;
			}
			m_spill.resize(n);
			return;
		}
		if (n <= InlineCap) {
			if (n > m_size) std::fill(m_inline.begin() + m_size, m_inline.begin() + n, 0u);
			m_size = static_cast<uint32_t>(n);
			return;
		}
		m_spill.assign(m_inline.begin(), m_inline.begin() + m_size);
		m_size = 0;
		m_spill.resize(n, 0u);
	}

	void clear() noexcept {
		m_size = 0;
		m_spill.clear();
	}

	[[nodiscard]] bool operator==(const SmallU32Vec& other) const noexcept {
		return size() == other.size() && std::equal(begin(), end(), other.begin());
	}

private:
	std::array<uint32_t, InlineCap> m_inline {};
	uint32_t                        m_size = 0;
	std::vector<uint32_t>           m_spill;
};

using Key     = std::vector<uint64_t>;
using Choices = SmallU32Vec<MaxChoices>;

enum class Kind : uint64_t { Opaque, Word, Pointer, Load, Op, Half, Join };

struct Atom {
	Kind        kind  = Kind::Opaque;
	uint32_t    width = 32;
	Key         args;
	const Inst* inst = nullptr;
};

struct Form {
	uint32_t                                   width    = 32;
	uint64_t                                   constant = 0;
	std::vector<std::pair<uint32_t, uint64_t>> terms;

	auto operator<=>(const Form&) const = default;
};

uint64_t WidthMask(uint32_t width) {
	return width >= 64 ? ~0ull : (1ull << width) - 1u;
}

class Store {
public:
	void Unbounded(uint32_t form) {
		if (std::ranges::find(m_unbounded, form) == m_unbounded.end()) m_unbounded.push_back(form);
	}
	[[nodiscard]] const std::vector<uint32_t>& UnboundedBases() const { return m_unbounded; }

	uint32_t InternAtom(Kind kind, uint32_t width, std::span<const uint64_t> args, const Inst* inst = nullptr) {
		if (m_atom_buckets.empty()) m_atom_buckets.assign(64, 0);
		if ((m_atoms.size() + 1) * 10 >= m_atom_buckets.size() * 7) RehashAtoms(m_atom_buckets.size() * 2);
		const uint64_t h    = HashAtom(kind, width, inst, args);
		const size_t   mask = m_atom_buckets.size() - 1;
		size_t         slot = static_cast<size_t>(h) & mask;
		while (m_atom_buckets[slot] != 0) {
			const uint32_t id = m_atom_buckets[slot] - 1;
			const Atom&    a  = m_atoms[id];
			if (a.kind == kind && a.width == width && a.inst == inst && std::ranges::equal(a.args, args)) return id;
			slot = (slot + 1) & mask;
		}
		const uint32_t id    = static_cast<uint32_t>(m_atoms.size());
		m_atoms.push_back({kind, width, Key(args.begin(), args.end()), inst});
		m_atom_buckets[slot] = id + 1;
		return id;
	}

	uint32_t AtomicVec(Kind kind, uint32_t width, Key args, const Inst* inst = nullptr) {
		if (m_atom_buckets.empty()) m_atom_buckets.assign(64, 0);
		if ((m_atoms.size() + 1) * 10 >= m_atom_buckets.size() * 7) RehashAtoms(m_atom_buckets.size() * 2);
		const uint64_t h    = HashAtom(kind, width, inst, args);
		const size_t   mask = m_atom_buckets.size() - 1;
		size_t         slot = static_cast<size_t>(h) & mask;
		while (m_atom_buckets[slot] != 0) {
			const uint32_t id = m_atom_buckets[slot] - 1;
			const Atom&    a  = m_atoms[id];
			if (a.kind == kind && a.width == width && a.inst == inst && a.args == args) return id;
			slot = (slot + 1) & mask;
		}
		const uint32_t id    = static_cast<uint32_t>(m_atoms.size());
		m_atoms.push_back({kind, width, std::move(args), inst});
		m_atom_buckets[slot] = id + 1;
		return id;
	}

	uint32_t Atomic(Kind kind, uint32_t width, std::initializer_list<uint64_t> args, const Inst* inst = nullptr) {
		return InternAtom(kind, width, std::span<const uint64_t>(args.begin(), args.size()), inst);
	}

	uint32_t InternNormalized(uint32_t width, uint64_t constant, std::span<const std::pair<uint32_t, uint64_t>> terms) {
		if (m_form_buckets.empty()) m_form_buckets.assign(64, 0);
		if ((m_forms.size() + 1) * 10 >= m_form_buckets.size() * 7) RehashForms(m_form_buckets.size() * 2);
		const uint64_t h     = HashFormParts(width, constant, terms);
		const size_t   bmask = m_form_buckets.size() - 1;
		size_t         slot  = static_cast<size_t>(h) & bmask;
		while (m_form_buckets[slot] != 0) {
			const uint32_t id = m_form_buckets[slot] - 1;
			const Form&    f  = m_forms[id];
			if (f.width == width && f.constant == constant && std::ranges::equal(f.terms, terms)) return id;
			slot = (slot + 1) & bmask;
		}
		const uint32_t id = static_cast<uint32_t>(m_forms.size());
		m_forms.push_back(Form {width, constant, std::vector<std::pair<uint32_t, uint64_t>>(terms.begin(), terms.end())});
		m_form_buckets[slot] = id + 1;
		return id;
	}

	uint32_t Make(Form form) {
		const auto mask = WidthMask(form.width);
		if (form.terms.size() == 2) {
			if (form.terms[1] < form.terms[0]) std::swap(form.terms[0], form.terms[1]);
		} else if (form.terms.size() > 2) {
			std::ranges::sort(form.terms);
		}
		size_t write = 0;
		for (size_t i = 0; i < form.terms.size();) {
			const uint32_t atom  = form.terms[i].first;
			uint64_t       scale = form.terms[i].second;
			size_t         j     = i + 1;
			while (j < form.terms.size() && form.terms[j].first == atom) {
				scale += form.terms[j].second;
				++j;
			}
			scale &= mask;
			if (scale != 0) form.terms[write++] = {atom, scale};
			i = j;
		}
		form.terms.resize(write);
		form.constant &= mask;
		if (m_form_buckets.empty()) m_form_buckets.assign(64, 0);
		if ((m_forms.size() + 1) * 10 >= m_form_buckets.size() * 7) RehashForms(m_form_buckets.size() * 2);
		const uint64_t h     = HashForm(form);
		const size_t   bmask = m_form_buckets.size() - 1;
		size_t         slot  = static_cast<size_t>(h) & bmask;
		while (m_form_buckets[slot] != 0) {
			const uint32_t id = m_form_buckets[slot] - 1;
			if (m_forms[id] == form) return id;
			slot = (slot + 1) & bmask;
		}
		const uint32_t id   = static_cast<uint32_t>(m_forms.size());
		m_forms.push_back(std::move(form));
		m_form_buckets[slot] = id + 1;
		return id;
	}

	[[nodiscard]] const Form& F(uint32_t id) const { return m_forms[id]; }
	[[nodiscard]] const Atom& A(uint32_t id) const { return m_atoms[id]; }

	uint32_t Constant(uint32_t width, uint64_t value) {
		return InternNormalized(width, value & WidthMask(width), {});
	}
	uint32_t Of(uint32_t atom, uint32_t width) {
		const std::pair<uint32_t, uint64_t> term {atom, 1};
		return InternNormalized(width, 0, {&term, 1});
	}
	uint32_t Op(uint32_t width, std::initializer_list<uint64_t> args) {
		return Of(Atomic(Kind::Op, width, args), width);
	}
	uint32_t OpVec(uint32_t width, Key args) {
		return Of(AtomicVec(Kind::Op, width, std::move(args)), width);
	}

	uint32_t Load(uint32_t address, uint32_t bytes, uint32_t checked_address = None) {
		const uint32_t width = bytes * 8u;
		return Of(Atomic(Kind::Load, width, {address, bytes, checked_address}), width);
	}

	uint32_t NextCheckedAddress(uint32_t address) {
		if (address == None || address == One) return address;
		const auto& args = OpOf(address, ScalarBuffer)->args;
		const auto  a1   = args[1];
		const auto  a2   = args[2];
		const auto  a3   = static_cast<uint32_t>(args[3]);
		return Op(64, {ScalarBuffer, a1, a2, Add(a3, Constant(64, 4))});
	}

	uint32_t Add(uint32_t a, uint32_t b, uint64_t factor = 1) {
		const auto& fa    = m_forms[a];
		const auto& fb    = m_forms[b];
		const auto  mask  = WidthMask(fa.width);
		const auto& ta    = fa.terms;
		const auto& tb    = fb.terms;
		m_scratch_terms.clear();
		size_t ia = 0;
		size_t ib = 0;
		while (ia < ta.size() && ib < tb.size()) {
			const uint32_t ka = ta[ia].first;
			const uint32_t kb = tb[ib].first;
			uint32_t       k  = ka;
			uint64_t       s  = 0;
			if (ka < kb) {
				s = ta[ia++].second;
			} else if (kb < ka) {
				k = kb;
				s = tb[ib++].second * factor;
			} else {
				s = ta[ia++].second + tb[ib++].second * factor;
			}
			s &= mask;
			if (s != 0) m_scratch_terms.emplace_back(k, s);
		}
		while (ia < ta.size()) {
			const uint64_t s = ta[ia].second & mask;
			if (s != 0) m_scratch_terms.emplace_back(ta[ia].first, s);
			++ia;
		}
		while (ib < tb.size()) {
			const uint64_t s = (tb[ib].second * factor) & mask;
			if (s != 0) m_scratch_terms.emplace_back(tb[ib].first, s);
			++ib;
		}
		return InternNormalized(fa.width, (fa.constant + fb.constant * factor) & mask, m_scratch_terms);
	}

	uint32_t Scale(uint32_t a, uint64_t factor) {
		if (factor == 1) return a;
		const auto& fa   = m_forms[a];
		const auto  mask = WidthMask(fa.width);
		m_scratch_terms.clear();
		for (const auto& [atom, scale]: fa.terms) {
			const uint64_t scaled = (scale * factor) & mask;
			if (scaled != 0) m_scratch_terms.emplace_back(atom, scaled);
		}
		return InternNormalized(fa.width, (fa.constant * factor) & mask, m_scratch_terms);
	}

	uint32_t Strip(uint32_t a) {
		const auto& fa = m_forms[a];
		if (fa.constant == 0) return a;
		m_scratch_terms = fa.terms;
		return InternNormalized(fa.width, 0, m_scratch_terms);
	}

	[[nodiscard]] std::optional<uint64_t> ConstantOf(uint32_t id) const {
		const auto& form = m_forms[id];
		return form.terms.empty() ? std::optional(form.constant) : std::nullopt;
	}

	[[nodiscard]] std::optional<uint32_t> AtomOf(uint32_t id) const {
		const auto& form = m_forms[id];
		if (form.constant != 0 || form.terms.size() != 1 || form.terms[0].second != 1) return std::nullopt;
		return form.terms[0].first;
	}

	[[nodiscard]] const Atom* OpOf(uint32_t id, uint64_t opcode) const {
		const auto atom = AtomOf(id);
		if (!atom) return nullptr;
		const auto& a = m_atoms[*atom];
		return a.kind == Kind::Op && !a.args.empty() && a.args[0] == opcode ? &a : nullptr;
	}

	uint32_t Widen(uint32_t id) {
		const auto& form = m_forms[id];
		if (form.width == 64) return id;
		if (form.terms.empty()) return Constant(64, form.constant);
		if (form.constant == 0 && form.terms.size() == 1 && form.terms[0].second < (1u << 16)) {
			const auto term = form.terms[0];
			return InternNormalized(64, 0, {&term, 1});
		}
		return Op(64, {Zext, id});
	}

	uint32_t Lo(uint32_t id) {
		const auto& form = m_forms[id];
		if (form.width == 32) return id;
		const uint64_t constant = form.constant;
		const size_t   n        = form.terms.size();
		uint32_t       result   = Constant(32, constant);
		for (size_t i = 0; i < n; ++i) {
			const auto [atom, scale] = m_forms[id].terms[i];
			result                   = Add(result, LoAtom(atom), scale);
		}
		return result;
	}

	uint32_t Hi(uint32_t id) {
		const auto& form = m_forms[id];
		if (form.width == 32) return Constant(32, 0);
		if (form.terms.empty()) return Constant(32, form.constant >> 32u);
		if (form.constant == 0 && form.terms.size() == 1 && form.terms[0].second == 1) {
			const auto& atom = m_atoms[form.terms[0].first];
			if (atom.width == 32) return Constant(32, 0);
			if (atom.kind == Kind::Pointer) return Of(Atomic(Kind::Word, 32, {atom.args[0] + 1u}), 32);
			if (atom.kind == Kind::Load) {
				const auto a0 = static_cast<uint32_t>(atom.args[0]);
				const auto a2 = static_cast<uint32_t>(atom.args[2]);
				return Load(Add(a0, Constant(64, 4)), 4, NextCheckedAddress(a2));
			}
			if (atom.kind == Kind::Join) return static_cast<uint32_t>(atom.args[1]);
		}
		return Of(Atomic(Kind::Half, 32, {id, 1}), 32);
	}

	uint32_t Join(uint32_t lo, uint32_t hi) {
		const auto high = ConstantOf(hi);
		if (high && *high == 0) return Widen(lo);
		if (const auto low = ConstantOf(lo); low && high) return Constant(64, *low | *high << 32u);
		const auto la = AtomOf(lo), ha = AtomOf(hi);
		if (la && ha) {
			const auto& l = m_atoms[*la];
			const auto& h = m_atoms[*ha];
			if (l.kind == Kind::Word && h.kind == Kind::Word && h.args[0] == l.args[0] + 1u) {
				return Of(Atomic(Kind::Pointer, 64, {l.args[0]}), 64);
			}
			if (l.kind == Kind::Load && h.kind == Kind::Load && l.args[1] == 4 && h.args[1] == 4) {
				const auto l0      = static_cast<uint32_t>(l.args[0]);
				const auto checked = static_cast<uint32_t>(l.args[2]);
				const auto h0      = h.args[0];
				const auto h2      = h.args[2];
				if (h0 == Add(l0, Constant(64, 4))) {
					return Load(l0, 8, NextCheckedAddress(checked) == h2 ? checked : One);
				}
			}
			if (l.kind == Kind::Half && h.kind == Kind::Half && l.args[0] == h.args[0] && l.args[1] == 0 && h.args[1] == 1) {
				return static_cast<uint32_t>(l.args[0]);
			}
			if (l.kind == Kind::Word && h.kind == Kind::Op && h.args.size() == 3 && h.args[0] == static_cast<uint64_t>(ValueOpcode::BitwiseAnd32) &&
			    h.args[2] == (Literal | 0xffffu)) {
				const auto inner = AtomOf(static_cast<uint32_t>(h.args[1]));
				if (inner && m_atoms[*inner].kind == Kind::Word && m_atoms[*inner].args[0] == l.args[0] + 1u) {
					return Of(Atomic(Kind::Pointer, 64, {l.args[0]}), 64);
				}
			}
		}
		return Of(Atomic(Kind::Join, 64, {lo, hi}), 64);
	}

private:
	uint32_t LoAtom(uint32_t id) {
		const auto& atom = m_atoms[id];
		if (atom.width == 32) return Of(id, 32);
		switch (atom.kind) {
			case Kind::Pointer: return Of(Atomic(Kind::Word, 32, {atom.args[0]}), 32);
			case Kind::Load: return Load(static_cast<uint32_t>(atom.args[0]), 4, static_cast<uint32_t>(atom.args[2]));
			case Kind::Join: return static_cast<uint32_t>(atom.args[0]);
			default: return Of(Atomic(Kind::Half, 32, {Of(id, 64), 0}), 32);
		}
	}

	std::vector<Atom>                                  m_atoms;
	std::vector<uint32_t>                              m_unbounded;
	std::vector<std::pair<uint32_t, uint64_t>>         m_scratch_terms;

	[[nodiscard]] static uint64_t HashFormParts(uint32_t width, uint64_t constant, std::span<const std::pair<uint32_t, uint64_t>> terms) noexcept {
		uint64_t h = Mix64(width);
		h          = HashCombine(h, constant);
		h          = HashCombine(h, terms.size());
		for (const auto& [atom, scale]: terms) {
			h = HashCombine(h, atom);
			h = HashCombine(h, scale);
		}
		return h;
	}

	[[nodiscard]] static uint64_t HashAtom(Kind kind, uint32_t width, const Inst* inst, std::span<const uint64_t> args) noexcept {
		uint64_t h = Mix64(static_cast<uint64_t>(kind));
		h          = HashCombine(h, width);
		h          = HashCombine(h, reinterpret_cast<uintptr_t>(inst));
		h          = HashCombine(h, args.size());
		for (uint64_t a: args) h = HashCombine(h, a);
		return h;
	}

	[[nodiscard]] static uint64_t HashForm(const Form& form) noexcept {
		return HashFormParts(form.width, form.constant, form.terms);
	}

	void RehashAtoms(size_t cap) {
		m_atom_buckets.assign(cap, 0);
		const size_t mask = cap - 1;
		for (uint32_t id = 0; id < m_atoms.size(); ++id) {
			const Atom& a    = m_atoms[id];
			size_t      slot = static_cast<size_t>(HashAtom(a.kind, a.width, a.inst, a.args)) & mask;
			while (m_atom_buckets[slot] != 0) slot = (slot + 1) & mask;
			m_atom_buckets[slot] = id + 1;
		}
	}

	void RehashForms(size_t cap) {
		m_form_buckets.assign(cap, 0);
		const size_t mask = cap - 1;
		for (uint32_t id = 0; id < m_forms.size(); ++id) {
			size_t slot = static_cast<size_t>(HashForm(m_forms[id])) & mask;
			while (m_form_buckets[slot] != 0) slot = (slot + 1) & mask;
			m_form_buckets[slot] = id + 1;
		}
	}

	std::vector<uint32_t> m_atom_buckets;
	std::vector<Form>     m_forms;
	std::vector<uint32_t> m_form_buckets;
};

void Cap(Choices& choices) {
	if (choices.size() <= 1) return;
	size_t write = 0;
	for (size_t i = 0; i < choices.size(); ++i) {
		const uint32_t c    = choices[i];
		bool           seen = false;
		for (size_t k = 0; k < write; ++k) {
			if (choices[k] == c) {
				seen = true;
				break;
			}
		}
		if (!seen) {
			choices[write++] = c;
			if (write == MaxChoices) break;
		}
	}
	choices.resize(write);
}

void Append(Choices& to, const Choices& from) {
	Cap(to);
	for (const uint32_t c: from) {
		if (to.size() >= MaxChoices) break;
		bool seen = false;
		for (size_t k = 0; k < to.size(); ++k) {
			if (to[k] == c) {
				seen = true;
				break;
			}
		}
		if (!seen) to.push_back(c);
	}
}

std::optional<uint32_t> ImmediateU32(Value value) {
	value = value.Resolve();
	if (!value.IsImmediate() || value.GetType() != Type::U32) return std::nullopt;
	return value.U32();
}

const Inst* ProducerOf(Value value, ValueOpcode opcode) {
	const auto* inst = value.Resolve().TryInstruction();
	return inst != nullptr && inst->GetOpcode() == opcode ? inst : nullptr;
}

class Order {
public:
	explicit Order(const Program& program) {
		m_index.Reserve(program.blocks.size());
		for (size_t index = 0; index < program.blocks.size(); ++index) m_index.TryEmplace(program.blocks[index], index);
	}

	[[nodiscard]] size_t Of(const Block* block) const {
		const auto* at = m_index.Find(block);
		return at == nullptr ? SIZE_MAX : *at;
	}

	[[nodiscard]] bool Carried(const Inst& inst) const {
		if (inst.GetOpcode() != ValueOpcode::Phi || inst.Parent() == nullptr) return false;
		if (inst.Parent()->terminator.loop_header) return true;
		const auto at = Of(inst.Parent());
		for (size_t index = 0; index < inst.NumArgs(); ++index) {
			if (Of(inst.PhiBlock(index)) >= at) return true;
		}
		return false;
	}

private:
	FlatPtrMap<const Block*, size_t, 16> m_index;
};

Value Incoming(const Inst& phi, const Block* from) {
	for (size_t index = 0; index < phi.NumArgs(); ++index) {
		if (phi.PhiBlock(index) == from) return phi.Arg(index);
	}
	return {};
}

using FForm = std::array<uint32_t, 7>;
class EdgeReach {
public:
	explicit EdgeReach(const Program& program, const Order& order): m_program(program) {
		m_order = &order;
		const size_t n = program.blocks.size();
		m_roots.reserve(4);
		m_succs.resize(n);
		m_visit.assign(n, 0);
		m_work.reserve(n < 64 ? n : 64);
		m_known.resize(n);
		m_known_ready.assign(n, 0);
		for (size_t i = 0; i < n; ++i) {
			const Block* block = program.blocks[i];
			if (block->ImmPredecessors().empty()) m_roots.push_back(block);
			auto& out = m_succs[i];
			out.reserve(block->ImmSuccessors().size());
			for (const auto* next: block->ImmSuccessors()) {
				const size_t ni = order.Of(next);
				if (ni < n) out.push_back(static_cast<uint32_t>(ni));
			}
		}
	}

	[[nodiscard]] bool Dead(const Block* block, const Block* from, const Block* target) const {
		const std::array<const Block*, 3> key {block, from, target};
		if (const auto* at = m_dead.Find(key)) return *at;
		const bool dead = Decided(block, from, target);
		m_dead.TryEmplace(key, dead);
		return dead;
	}

private:
	using Known = std::vector<std::pair<Value, bool>>;

	bool Reaches(const Block* from, const Block* to, const Block* avoid) const {
		if (from == avoid) return false;
		const size_t n        = m_program.blocks.size();
		const size_t from_idx = m_order->Of(from);
		const size_t to_idx   = m_order->Of(to);
		if (from_idx >= n || to_idx >= n) return false;
		if (from_idx == to_idx) return true;
		const size_t avoid_idx = avoid != nullptr ? m_order->Of(avoid) : SIZE_MAX;
		if (++m_visit_gen == 0) {
			std::ranges::fill(m_visit, 0);
			m_visit_gen = 1;
		}
		const uint32_t gen = m_visit_gen;
		m_visit[from_idx]  = gen;
		m_work.clear();
		m_work.push_back(static_cast<uint32_t>(from_idx));
		while (!m_work.empty()) {
			const uint32_t b = m_work.back();
			m_work.pop_back();
			for (const uint32_t next: m_succs[b]) {
				if (next == avoid_idx || m_visit[next] == gen) continue;
				if (next == to_idx) return true;
				m_visit[next] = gen;
				m_work.push_back(next);
			}
		}
		return false;
	}

	[[nodiscard]] bool Dominates(const Block* dominator, const Block* block) const {
		if (dominator == block) return true;
		if (m_roots.empty()) return false;
		return std::ranges::none_of(m_roots, [&](const Block* root) { return Reaches(root, block, dominator); });
	}

	void Learn(Known& known, Value value, bool truth, const Block* taken, const Block* branch, uint32_t depth = 0) const {
		value = value.Resolve();
		if (value.IsImmediate() || depth > 8) return;
		const auto* inst = value.TryInstruction();
		if (inst == nullptr || inst->Parent() == nullptr || Reaches(taken, inst->Parent(), branch)) return;
		known.emplace_back(value, truth);
		switch (inst->GetOpcode()) {
			case ValueOpcode::ConditionRef:
				if (inst->Flags<CFG::BranchCondition>() == CFG::BranchCondition::ScalarInstruction) {
					Learn(known, inst->Arg(0), truth, taken, branch, depth + 1);
				}
				break;
			case ValueOpcode::LogicalNot: Learn(known, inst->Arg(0), !truth, taken, branch, depth + 1); break;
			case ValueOpcode::LogicalAnd:
				if (truth) {
					Learn(known, inst->Arg(0), true, taken, branch, depth + 1);
					Learn(known, inst->Arg(1), true, taken, branch, depth + 1);
				}
				break;
			case ValueOpcode::LogicalOr:
				if (!truth) {
					Learn(known, inst->Arg(0), false, taken, branch, depth + 1);
					Learn(known, inst->Arg(1), false, taken, branch, depth + 1);
				}
				break;
			default: break;
		}
	}

	const Known& KnownAt(const Block* from) const {
		const size_t from_idx = m_order->Of(from);
		if (from_idx < m_known_ready.size() && m_known_ready[from_idx] != 0) return m_known[from_idx];
		Known known;
		for (const auto* block: m_program.blocks) {
			const auto& term = block->terminator;
			if (block->condition.IsEmpty() || term.true_block == nullptr || term.false_block == nullptr ||
			    term.true_block == term.false_block || !Dominates(block, from)) {
				continue;
			}
			const bool taken = Reaches(term.true_block, from, block);
			if (taken != Reaches(term.false_block, from, block)) {
				Learn(known, block->condition, taken, taken ? term.true_block : term.false_block, block);
			}
		}
		if (from_idx < m_known_ready.size()) {
			m_known[from_idx]       = std::move(known);
			m_known_ready[from_idx] = 1;
			return m_known[from_idx];
		}
		return *m_known_fallback.TryEmplace(from, std::move(known)).first;
	}

	static std::optional<bool> Evaluate(Value value, const Block* block, const Block* from, const Known& known, uint32_t depth) {
		value = value.Resolve();
		if (value.IsEmpty() || depth > 16) return std::nullopt;
		if (value.IsImmediate()) return value.GetType() == Type::U1 ? std::optional(value.U1()) : std::nullopt;
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return std::nullopt;
		if (inst->GetOpcode() == ValueOpcode::Phi && block != nullptr && inst->Parent() == block) {
			for (size_t index = 0; index < inst->NumArgs(); ++index) {
				if (inst->PhiBlock(index) == from) return Evaluate(inst->Arg(index), nullptr, from, known, depth + 1);
			}
			return std::nullopt;
		}
		for (const auto& [fact, truth]: known) {
			if (fact == value) return truth;
		}
		switch (inst->GetOpcode()) {
			case ValueOpcode::ConditionRef:
				if (inst->Flags<CFG::BranchCondition>() == CFG::BranchCondition::ScalarInstruction) {
					return Evaluate(inst->Arg(0), block, from, known, depth + 1);
				}
				return std::nullopt;
			case ValueOpcode::LogicalNot: {
				const auto inner = Evaluate(inst->Arg(0), block, from, known, depth + 1);
				return inner ? std::optional(!*inner) : std::nullopt;
			}
			case ValueOpcode::LogicalAnd:
			case ValueOpcode::LogicalOr: {
				const bool any = inst->GetOpcode() == ValueOpcode::LogicalOr;
				const auto a = Evaluate(inst->Arg(0), block, from, known, depth + 1);
				const auto b = Evaluate(inst->Arg(1), block, from, known, depth + 1);
				if (a == any || b == any) return any;
				if (a && b) return !any;
				return std::nullopt;
			}
			case ValueOpcode::SelectU1: {
				const auto pick = Evaluate(inst->Arg(0), block, from, known, depth + 1);
				return pick ? Evaluate(inst->Arg(*pick ? 1 : 2), block, from, known, depth + 1) : std::nullopt;
			}
			default: return std::nullopt;
		}
	}

	[[nodiscard]] bool Decided(const Block* block, const Block* from, const Block* target) const {
		const auto& term = block->terminator;
		if (block == target || block->condition.IsEmpty() || term.true_block == nullptr || term.false_block == nullptr ||
		    term.true_block == term.false_block) {
			return false;
		}
		if (Reaches(block, from, nullptr)) return false;
		const bool onward = Reaches(term.true_block, target, nullptr);
		if (onward == Reaches(term.false_block, target, nullptr)) return false;
		const auto taken = Evaluate(block->condition, block, from, KnownAt(from), 0);
		return taken.has_value() && *taken != onward;
	}

	const Program&                                                           m_program;
	std::vector<const Block*>                                                m_roots;
	const Order*                           m_order = nullptr;
	std::vector<std::vector<uint32_t>>     m_succs;
	mutable std::vector<uint32_t>          m_visit;
	mutable uint32_t                       m_visit_gen = 0;
	mutable std::vector<uint32_t>          m_work;
	mutable FlatDeadMap                    m_dead;
	mutable std::vector<Known>             m_known;
	mutable std::vector<uint8_t>           m_known_ready;
	mutable FlatPtrMap<const Block*, Known, 4> m_known_fallback;
};

using World = std::array<std::vector<Value>, 6>;

struct Blas {
	uint32_t address = 0;
	bool     packed  = false;
};

std::optional<Blas> BlasOf(Store& store, uint32_t form);

class Evaluator {
public:
	Evaluator(const Program& program, const Order& order, Store& store, Value active)
	    : m_program(program), m_order(order), m_store(store) {
		if (!active.IsEmpty()) AddFact(active);
	}

	Evaluator& Toward(const EdgeReach& reach, const Block* target) {
		m_reach  = &reach;
		m_target = target;
		return *this;
	}

	std::optional<bool> Decide(Value condition, uint32_t depth = 0) const {
		condition = condition.Resolve();
		if (condition.IsEmpty() || depth > 12) return std::nullopt;
		if (condition.IsImmediate()) return condition.GetType() == Type::U1 ? std::optional(condition.U1()) : std::nullopt;
		if (std::ranges::find(m_facts, condition) != m_facts.end()) return true;
		const auto* inst = condition.TryInstruction();
		switch (inst->GetOpcode()) {
			case ValueOpcode::ConditionRef: return Decide(inst->Arg(0), depth + 1);
			case ValueOpcode::LogicalNot: {
				const auto inner = Decide(inst->Arg(0), depth + 1);
				return inner ? std::optional(!*inner) : std::nullopt;
			}
			case ValueOpcode::LogicalAnd:
			case ValueOpcode::LogicalOr: {
				const bool any = inst->GetOpcode() == ValueOpcode::LogicalOr;
				const auto a = Decide(inst->Arg(0), depth + 1), b = Decide(inst->Arg(1), depth + 1);
				if (a == any || b == any) return any;
				if (a && b) return !any;
				return std::nullopt;
			}
			case ValueOpcode::SelectU1: {
				const auto pick = Decide(inst->Arg(0), depth + 1);
				return pick ? Decide(inst->Arg(*pick ? 1 : 2), depth + 1) : std::nullopt;
			}
			default: return std::nullopt;
		}
	}

	Value Strip(Value value) const {
		for (uint32_t depth = 0; depth < 32; ++depth) {
			value            = value.Resolve();
			const auto* inst = value.TryInstruction();
			if (inst == nullptr) break;
			const auto op = inst->GetOpcode();
			if (op == ValueOpcode::BitCastF32U32 || op == ValueOpcode::BitCastU32F32 || op == ValueOpcode::ReadFirstLane ||
			    op == ValueOpcode::ReadLane) {
				value = inst->Arg(0);
				continue;
			}
			if (op == ValueOpcode::SelectU32 || op == ValueOpcode::SelectF32) {
				const auto pick = Decide(inst->Arg(0));
				if (!pick) break;
				value = inst->Arg(*pick ? 1 : 2);
				continue;
			}
			break;
		}
		return value;
	}

	uint32_t AlignDword(uint32_t value) {
		const auto& form = m_store.F(value);
		if (std::ranges::all_of(form.terms, [](const auto& term) { return (term.second & 3u) == 0u; })) {
			return (form.constant & ~uint64_t {3}) == form.constant ? value : m_store.InternNormalized(form.width, form.constant & ~uint64_t {3}, form.terms);
		}
		return m_store.Op(32, {static_cast<uint64_t>(ValueOpcode::BitwiseAnd32), value, Literal | 0xfffffffcu});
	}

	uint32_t AlignAddress(uint32_t value) {
		const auto& form = m_store.F(value);
		if (std::ranges::all_of(form.terms, [](const auto& term) { return (term.second & 3u) == 0u; })) {
			return (form.constant & ~uint64_t {3}) == form.constant ? value : m_store.InternNormalized(form.width, form.constant & ~uint64_t {3}, form.terms);
		}
		return m_store.Op(64, {DwordBase, value});
	}

	Choices Word(Value value) {
		value = value.Resolve();
		if (value.IsImmediate()) {
			switch (value.GetType()) {
				case Type::U32: return {m_store.Constant(32, value.U32())};
				case Type::F32: return {m_store.Constant(32, std::bit_cast<uint32_t>(value.F32Value()))};
				case Type::U1: return {m_store.Constant(32, value.U1() ? 1u : 0u)};
				default: return {};
			}
		}
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return {};
		if (const auto* at = m_words.Find(inst)) return *at;
		if (!m_busy.Insert(inst)) return {Opaque(*inst, 32)};
		auto result = WordOf(*inst);
		m_busy.Erase(inst);
		Cap(result);
		m_words[inst] = result;
		return result;
	}

	Choices Wide(Value value) {
		value = value.Resolve();
		if (value.IsImmediate()) {
			return value.GetType() == Type::U64 ? Choices {m_store.Constant(64, value.U64())} : Choices {};
		}
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return {};
		if (const auto* at = m_wides.Find(inst)) return *at;
		if (!m_busy.Insert(inst)) return {Opaque(*inst, 64)};
		auto result = WideOf(*inst);
		m_busy.Erase(inst);
		Cap(result);
		m_wides[inst] = result;
		return result;
	}

	Choices Pair(Value lo, Value hi, uint32_t depth = 0) {
		lo = lo.Resolve();
		hi = hi.Resolve();
		if (depth > 48) return {};
		const auto* l = lo.TryInstruction();
		const auto* h = hi.TryInstruction();
		if (l != nullptr && l->GetOpcode() == ValueOpcode::SelectU32) {
			if (const auto pick = Decide(l->Arg(0))) return Pair(l->Arg(*pick ? 1 : 2), hi, depth + 1);
		}
		if (h != nullptr && h->GetOpcode() == ValueOpcode::SelectU32) {
			if (const auto pick = Decide(h->Arg(0))) return Pair(lo, h->Arg(*pick ? 1 : 2), depth + 1);
		}
		if (l != nullptr && h != nullptr && l->GetOpcode() == ValueOpcode::SelectU32 &&
		    h->GetOpcode() == ValueOpcode::SelectU32 && l->Arg(0).Resolve() == h->Arg(0).Resolve()) {
			auto result = Pair(l->Arg(1), h->Arg(1), depth + 1);
			Append(result, Pair(l->Arg(2), h->Arg(2), depth + 1));
			return result;
		}
		if (l != nullptr && h != nullptr && l->GetOpcode() == ValueOpcode::Phi && h->GetOpcode() == ValueOpcode::Phi &&
		    l->Parent() == h->Parent()) {
			if (m_order.Carried(*l)) return {Carried(*l, *h)};
			if (!m_busy.Insert(l)) return {Opaque(*l, 64)};
			Choices result;
			for (size_t index = 0; index < l->NumArgs(); ++index) {
				if (Unreached(*l, index, h)) continue;
				const auto from = l->PhiBlock(index);
				Append(result, Pair(l->Arg(index), Incoming(*h, from), depth + 1));
			}
			m_busy.Erase(l);
			return result;
		}
		std::vector<Value> leaves;
		Flatten(hi, leaves, 0);
		std::vector<const Inst*> carries;
		std::vector<const Inst*> highs;
		uint32_t                 high = 0;
		Choices                  rest {m_store.Constant(32, 0)};
		for (const auto leaf: leaves) {
			if (const auto* carry = CarryOf(leaf)) {
				carries.push_back(carry);
			} else if (const auto* product = ProducerOf(leaf, ValueOpcode::UMulHi)) {
				highs.push_back(product);
			} else if (const auto constant = ImmediateU32(leaf)) {
				high += *constant;
			} else {
				Choices next;
				for (const auto sum: rest) {
					for (const auto word: Word(leaf)) next.push_back(m_store.Add(sum, word));
				}
				Cap(next);
				rest = std::move(next);
			}
		}
		Choices result;
		for (const auto& lift: Lift(lo, 0, leaves, rest.size() == 1)) {
			if (lift.adds.size() != carries.size() ||
			    !std::ranges::all_of(carries, [&](const Inst* carry) { return std::ranges::find(lift.adds, carry) != lift.adds.end(); })) {
				continue;
			}
			if (lift.products.size() != highs.size() ||
			    !std::ranges::all_of(highs, [&](const Inst* product) {
				    return std::ranges::any_of(lift.products, [&](const Inst* low) {
					    const auto a = low->Arg(0).Resolve(), b = low->Arg(1).Resolve();
					    const auto c = product->Arg(0).Resolve(), d = product->Arg(1).Resolve();
					    return (a == c && b == d) || (a == d && b == c);
				    });
			    })) {
				continue;
			}
			if (std::ranges::find(rest, lift.expected) == rest.end()) continue;
			result.push_back(m_store.Add(lift.form, m_store.Constant(64, static_cast<uint64_t>(high) << 32u)));
		}
		if (result.empty()) {
			Choices loose;
			for (const auto low: Word(lo)) {
				for (const auto top: Word(hi)) (Adjacent(low, top) ? result : loose).push_back(m_store.Join(low, top));
			}
			Append(result, loose);
		}
		Cap(result);
		return result;
	}

	bool Adjacent(uint32_t low, uint32_t high) {
		const auto la = m_store.AtomOf(low);
		if (!la || m_store.A(*la).kind != Kind::Load || m_store.A(*la).args[1] != 4) return false;
		const auto next = m_store.Add(static_cast<uint32_t>(m_store.A(*la).args[0]), m_store.Constant(64, 4));
		auto       word = high;
		if (const auto* cut = m_store.OpOf(high, static_cast<uint64_t>(ValueOpcode::BitwiseAnd32)); cut != nullptr && cut->args.size() == 3) {
			if ((cut->args[2] & Literal) != 0 && (cut->args[1] & Literal) == 0) word = static_cast<uint32_t>(cut->args[1]);
			if ((cut->args[1] & Literal) != 0 && (cut->args[2] & Literal) == 0) word = static_cast<uint32_t>(cut->args[2]);
		}
		const auto ha = m_store.AtomOf(word);
		return ha && m_store.A(*ha).kind == Kind::Load && m_store.A(*ha).args[1] == 4 && m_store.A(*ha).args[0] == next;
	}

	Choices Expanded(Value value) {
		value            = Strip(value);
		const auto* inst = value.TryInstruction();
		Choices     result;
		if (inst != nullptr && inst->GetOpcode() == ValueOpcode::CompositeConstructU64) {
			const auto* l = Strip(inst->Arg(0)).TryInstruction();
			const auto* h = Strip(inst->Arg(1)).TryInstruction();
			if (l != nullptr && h != nullptr && m_order.Carried(*l) && m_order.Carried(*h) && l->Parent() == h->Parent()) {
				for (size_t index = 0; index < l->NumArgs(); ++index) {
					if (auto* edge = Along(*l, index)) Append(result, edge->Pair(l->Arg(index), Incoming(*h, l->PhiBlock(index))));
				}
			}
		} else if (inst != nullptr && m_order.Carried(*inst) && TypeOf(inst->GetOpcode()) != Type::U32) {
			for (size_t index = 0; index < inst->NumArgs(); ++index) {
				if (auto* edge = Along(*inst, index)) Append(result, edge->Wide(inst->Arg(index)));
			}
		}
		Append(result, Wide(value));
		return result;
	}

	Choices Unroll(uint32_t form) {
		const auto atom = m_store.AtomOf(form);
		if (!atom) return {form};
		const auto a = m_store.A(*atom);
		if (a.kind == Kind::Opaque && a.width == 64 && a.args.empty() && a.inst != nullptr && m_order.Carried(*a.inst)) {
			Choices result;
			for (size_t index = 0; index < a.inst->NumArgs(); ++index) {
				if (auto* edge = Along(*a.inst, index)) Append(result, edge->Wide(a.inst->Arg(index)));
			}
			return result;
		}
		if (a.kind != Kind::Opaque || a.width != 64 || a.args.size() != 1 || a.inst == nullptr) return {form};
		const auto* high = reinterpret_cast<const Inst*>(static_cast<uintptr_t>(a.args[0]));
		Choices     result;
		for (size_t index = 0; index < a.inst->NumArgs(); ++index) {
			if (auto* edge = Along(*a.inst, index)) Append(result, edge->Pair(a.inst->Arg(index), Incoming(*high, a.inst->PhiBlock(index))));
		}
		return result;
	}

	Choices Bases(uint32_t form, uint32_t depth = 0) {
		const auto atom = m_store.AtomOf(form);
		if (!atom || depth > 3) return {};
		const auto a = m_store.A(*atom);
		Choices    result;
		if (a.kind == Kind::Op && a.args.size() == 3 && a.args[0] == static_cast<uint64_t>(ValueOpcode::ShiftRightLogical64) &&
		    a.args[2] == (Literal | 3u)) {
			for (const auto base: Unroll(static_cast<uint32_t>(a.args[1]))) Append(result, {base});
		} else if (a.kind == Kind::Opaque && a.width == 64 && a.args.size() == 1) {
			for (const auto carried: Unroll(form)) {
				if (carried != form) Append(result, Bases(carried, depth + 1));
			}
		} else if (a.kind == Kind::Join && a.width == 64) {
			const auto address = m_store.Scale(form, 8);
			if (BlasOf(m_store, address)) Append(result, {address});
		}
		return result;
	}

	Choices Address(const Inst& load) {
		const auto& memory = m_program.memory_info[load.Flags<MemoryFlags>().index];
		auto        offset = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(memory.offset)));
		const bool  scalar = memory.kind == ResourceKind::ScalarAddress;
		if (scalar) offset &= ~uint64_t {3};
		Choices     bases;
		auto&       ev = load.NumArgs() > 3 ? Given(load.Arg(3)) : *this;
		if (memory.address_is_full) {
			bases = ev.Pair(load.Arg(1), load.Arg(2));
			if (scalar) {
				for (auto& base: bases) base = AlignAddress(base);
			}
		} else {
			const auto* handle = ProducerOf(load.Arg(0), ValueOpcode::GetAddressResource);
			if (handle == nullptr) return {};
			for (const auto base: ev.Pair(handle->Arg(0), handle->Arg(1))) {
				for (const auto index: ev.Word(load.Arg(1)))
					bases.push_back(m_store.Add(scalar ? AlignAddress(base) : base,
					                            m_store.Widen(scalar ? AlignDword(index) : index)));
			}
		}
		Choices result;
		for (const auto base: bases) result.push_back(m_store.Add(base, m_store.Constant(64, offset)));
		Cap(result);
		return result;
	}

	Choices ScalarBufferLoads(const Inst& read, uint32_t bytes) {
		const auto& memory = m_program.memory_info[read.Flags<MemoryFlags>().index];
		const auto* buffer = ProducerOf(read.Arg(0), ValueOpcode::GetBufferResource);
		if (buffer == nullptr) return {};
		const auto counts = Word(buffer->Arg(2));
		Choices result;
		for (const auto base: Pair(buffer->Arg(0), buffer->Arg(1))) {
			const auto start = m_store.Op(64, {Base48, base});
			for (const auto index: Word(read.Arg(1))) {
				const auto aligned = AlignDword(index);
				const auto immediate = m_store.Constant(64, memory.offset & ~3u);
				const auto offset = m_store.Add(m_store.Widen(aligned), immediate);
				const auto exact_offset = m_store.Add(m_store.Op(64, {Zext, aligned}), immediate);
				const auto checked = counts.size() == 1 ? m_store.Op(64, {ScalarBuffer, base, counts[0], exact_offset}) : One;
				result.push_back(m_store.Load(m_store.Add(start, offset), bytes, checked));
			}
		}
		Cap(result);
		return result;
	}

	static bool Low16(Value value) {
		value = value.Resolve();
		if (const auto word = ImmediateU32(value)) return *word <= 0xffffu;
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return false;
		switch (inst->GetOpcode()) {
			case ValueOpcode::BitwiseAnd32:
				return (ImmediateU32(inst->Arg(0)) && *ImmediateU32(inst->Arg(0)) <= 0xffffu) ||
				       (ImmediateU32(inst->Arg(1)) && *ImmediateU32(inst->Arg(1)) <= 0xffffu);
			case ValueOpcode::ShiftRightLogical32: {
				const auto shift = ImmediateU32(inst->Arg(1));
				return shift && *shift >= 16u && *shift < 32u;
			}
			default: return false;
		}
	}

	Choices LoadedBufferAddress(const Inst& load) {
		const auto& memory = m_program.memory_info[load.Flags<MemoryFlags>().index];
		const auto* buffer = ProducerOf(load.Arg(0), ValueOpcode::GetBufferResource);
		if (buffer == nullptr || memory.typed || memory.formatted || memory.data_bits != 32u) return {};
		if (const auto word3 = ImmediateU32(buffer->Arg(3)); !word3 || (*word3 & (1u << 23u)) != 0u) return {};
		Value          high   = buffer->Arg(1).Resolve();
		uint32_t       stride = 0;
		bool           known  = false;
		bool           proven = true;
		if (const auto word = ImmediateU32(high)) {
			if ((*word >> 30u) != 0u) return {};
			known  = true;
			stride = *word >> 16u & 0x3fffu;
			high   = Value(*word & 0xffffu);
		} else if (const auto* merged = ProducerOf(high, ValueOpcode::BitwiseOr32)) {
			for (uint32_t side = 0; side < 2; ++side) {
				const auto bits = ImmediateU32(merged->Arg(side));
				if (!bits || (*bits & 0xffffu) != 0u || (*bits >> 30u) != 0u) continue;
				known  = true;
				proven = Low16(merged->Arg(1 - side));
				stride = *bits >> 16u & 0x3fffu;
				high   = merged->Arg(1 - side);
				break;
			}
		}
		if (!known || (memory.idxen && stride == 0u)) return {};
		Choices offsets {m_store.Constant(64, memory.offset)};
		const auto add_words = [&](Value value, uint64_t scale) {
			if (ImmediateU32(value) == 0u) return;
			Choices next;
			for (const auto offset: offsets) {
				for (const auto word: Word(value)) next.push_back(m_store.Add(offset, m_store.Scale(m_store.Widen(word), scale)));
			}
			Cap(next);
			offsets = std::move(next);
		};
		if (memory.idxen) add_words(load.Arg(1), stride);
		if (memory.offen) add_words(load.Arg(2), 1);
		add_words(load.Arg(3), 1);
		Choices result;
		for (const auto base: Pair(buffer->Arg(0), high)) {
			if (!proven) m_store.Unbounded(base);
			for (const auto offset: offsets) result.push_back(m_store.Add(base, offset));
		}
		Cap(result);
		return result;
	}

	Choices RuntimeBufferAddress(const Inst& load) {
		const auto& memory = m_program.memory_info[load.Flags<MemoryFlags>().index];
		const auto* buffer = ProducerOf(load.Arg(0), ValueOpcode::GetBufferResource);
		if (buffer == nullptr || memory.typed || memory.formatted || memory.data_bits != 32u || memory.offen) return {};
		if (const auto word3 = ImmediateU32(buffer->Arg(3)); word3 && (*word3 & (1u << 23u)) != 0u) return {};
		if (ImmediateU32(load.Arg(3)) != 0u) return {};
		const auto bases = Pair(buffer->Arg(0), buffer->Arg(1));
		const auto sizes = Word(buffer->Arg(2));
		const auto flags = Word(buffer->Arg(3));
		const auto index = memory.idxen ? Word(load.Arg(1)) : Choices {m_store.Constant(32, 0)};
		if (bases.size() != 1 || sizes.size() != 1 || flags.size() != 1 || index.size() != 1) return {};
		return {m_store.Op(64, {BufferRecord, bases[0], sizes[0], flags[0], m_store.Widen(index[0]), m_store.Constant(64, memory.offset)})};
	}

	uint32_t RuntimeBufferWord(const Inst& load) {
		const auto address = RuntimeBufferAddress(load);
		if (address.empty()) return Opaque(load, 32);
		return m_store.Of(m_store.Atomic(Kind::Opaque, 32, {address[0]}, &load), 32);
	}

	Choices LoadedBufferWord(const Inst& load, uint32_t component) {
		Choices result;
		for (const auto address: LoadedBufferAddress(load)) {
			result.push_back(m_store.Load(m_store.Add(address, m_store.Constant(64, component * 4u)), 4, One));
		}
		return result;
	}

	[[nodiscard]] static bool LoadsBufferWords(const Inst& inst) {
		switch (inst.GetOpcode()) {
			case ValueOpcode::LoadBufferU32:
			case ValueOpcode::LoadBufferU32x2:
			case ValueOpcode::LoadBufferU32x3:
			case ValueOpcode::LoadBufferU32x4: return true;
			default: return false;
		}
	}

	[[nodiscard]] static const Inst* BufferWordRead(Value value) {
		const auto* inst = value.Resolve().TryInstruction();
		if (inst == nullptr) return nullptr;
		if (inst->GetOpcode() == ValueOpcode::LoadBufferU32) return inst;
		switch (inst->GetOpcode()) {
			case ValueOpcode::CompositeExtractU32x2:
			case ValueOpcode::CompositeExtractU32x3:
			case ValueOpcode::CompositeExtractU32x4: {
				const auto* load = inst->Arg(0).Resolve().TryInstruction();
				return load != nullptr && LoadsBufferWords(*load) ? inst : nullptr;
			}
			default: return nullptr;
		}
	}

	std::vector<FForm> Float(Value value, const World& world, uint32_t depth = 0) {
		value = value.Resolve();
		if (depth > 48) return {};
		for (uint32_t k = 0; k < 6; ++k) {
			if (std::ranges::find(world[k], value) != world[k].end()) return {Single(k, One)};
		}
		if (const auto* read = value.TryInstruction();
		    read != nullptr && (read->GetOpcode() == ValueOpcode::ReadConstBuffer || read->GetOpcode() == ValueOpcode::LoadAddressU32 ||
		                        BufferWordRead(value) != nullptr)) {
			const auto words = Word(value);
			for (uint32_t k = 0; k < 6 && words.size() == 1; ++k) {
				for (const auto other: world[k]) {
					const auto* same = other.TryInstruction();
					if (same == nullptr || same == read || same->GetOpcode() != read->GetOpcode()) continue;
					const auto theirs = Word(other);
					if (theirs.size() == 1 && theirs.front() == words.front()) return {Single(k, One)};
				}
			}
		}
		if (const auto mine = SignedRead(value)) {
			const auto* read  = mine->first.TryInstruction();
			const auto  words = Word(mine->first);
			for (uint32_t k = 0; k < 6; ++k) {
				for (const auto other: world[k]) {
					const auto theirs = SignedRead(other);
					if (!theirs || theirs->second != mine->second) continue;
					const auto* same_read = theirs->first.TryInstruction();
					if (same_read == read) return {Single(k, One)};
					if (same_read->GetOpcode() != read->GetOpcode() || words.size() != 1) continue;
					const auto same = Word(theirs->first);
					if (same.size() == 1 && same.front() == words.front()) return {Single(k, One)};
				}
			}
		}
		if (value.IsImmediate()) {
			const auto bits = value.GetType() == Type::F32 ? std::bit_cast<uint32_t>(value.F32Value())
			                  : value.GetType() == Type::U32 ? value.U32()
			                                                 : 1u;
			if ((bits & 0x7fffffffu) == 0) return {Empty()};
			return {Single(6, m_store.Constant(32, bits))};
		}
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return {};
		if (const auto* at = m_floats.Find(inst)) return *at;
		auto result = FloatOf(*inst, value, world, depth);
		m_floats[inst] = result;
		return result;
	}

	std::optional<std::pair<Value, bool>> SignedRead(Value value) {
		bool negated = false;
		for (uint32_t depth = 0; depth < 8; ++depth) {
			value            = value.Resolve();
			const auto* inst = value.TryInstruction();
			if (inst == nullptr) return std::nullopt;
			switch (inst->GetOpcode()) {
				case ValueOpcode::BitCastF32U32:
				case ValueOpcode::BitCastU32F32: value = inst->Arg(0); continue;
				case ValueOpcode::FPNeg32:
					negated = !negated;
					value   = inst->Arg(0);
					continue;
				case ValueOpcode::ReadConstBuffer:
				case ValueOpcode::LoadAddressU32: return std::pair {value, negated};
				default: return BufferWordRead(value) != nullptr ? std::optional {std::pair {value, negated}} : std::nullopt;
			}
		}
		return std::nullopt;
	}

	std::vector<FForm> FloatOf(const Inst& node, Value value, const World& world, uint32_t depth) {
		const auto* inst = &node;
		switch (inst->GetOpcode()) {
			case ValueOpcode::BitCastF32U32:
			case ValueOpcode::BitCastU32F32:
			case ValueOpcode::ReadFirstLane:
			case ValueOpcode::ReadLane:
			case ValueOpcode::FPNeg32: return Float(inst->Arg(0), world, depth + 1);
			case ValueOpcode::SelectU32:
			case ValueOpcode::SelectF32: {
				if (const auto pick = Decide(inst->Arg(0))) return Float(inst->Arg(*pick ? 1 : 2), world, depth + 1);
				auto result = Float(inst->Arg(1), world, depth + 1);
				for (const auto& other: Float(inst->Arg(2), world, depth + 1)) result.push_back(other);
				return Limit(std::move(result));
			}
			case ValueOpcode::Phi: {
				if (m_order.Carried(*inst) || !m_busy.Insert(inst)) break;
				std::vector<FForm> result;
				for (size_t index = 0; index < inst->NumArgs(); ++index) {
					for (const auto& other: Float(inst->Arg(index), world, depth + 1)) result.push_back(other);
				}
				m_busy.Erase(inst);
				return Limit(std::move(result));
			}
			case ValueOpcode::FPAdd32:
			case ValueOpcode::FPSub32: return Merge(Float(inst->Arg(0), world, depth + 1), Float(inst->Arg(1), world, depth + 1));
			case ValueOpcode::FPMul32: return Product(Float(inst->Arg(0), world, depth + 1), Float(inst->Arg(1), world, depth + 1));
			case ValueOpcode::FPFma32:
			case ValueOpcode::FPMad32:
				return Merge(Product(Float(inst->Arg(0), world, depth + 1), Float(inst->Arg(1), world, depth + 1)),
				             Float(inst->Arg(2), world, depth + 1));
			default: break;
		}
		std::vector<FForm> result;
		for (const auto word: Word(value)) result.push_back(Single(6, word));
		return result;
	}

private:
	struct LiftResult {
		uint32_t                 form     = 0;
		uint32_t                 expected = 0;
		std::vector<const Inst*> adds;
		std::vector<const Inst*> products;
	};

	[[nodiscard]] bool Unreached(const Inst& phi, size_t index, const Inst* high = nullptr) const {
		const auto* join = phi.Parent();
		if (m_reach == nullptr || m_target == nullptr || !m_reach->Dead(join, phi.PhiBlock(index), m_target)) return false;
		const auto used_at_join = [join](const Inst& part) {
			return std::ranges::any_of(part.Uses(), [join](const Use& use) { return use.user->Parent() == join; });
		};
		return !used_at_join(phi) && (high == nullptr || !used_at_join(*high));
	}

	Evaluator& Given(Value fact) {
		fact = fact.Resolve();
		const auto* inst = fact.TryInstruction();
		if (inst == nullptr || fact.GetType() != Type::U1 || std::ranges::find(m_facts, fact) != m_facts.end()) return *this;
		auto& child = m_given[inst];
		if (!child) {
			child          = std::make_unique<Evaluator>(m_program, m_order, m_store, Value {});
			child->m_facts = m_facts;
			child->m_reach  = m_reach;
			child->m_target = m_target;
			child->AddFact(fact);
		}
		return *child;
	}

	Evaluator* Along(const Inst& phi, size_t index) {
		const auto* header = phi.Parent();
		const auto* from   = phi.PhiBlock(index);
		std::vector<Value> extra;
		for (const auto fact: m_facts) {
			const auto* inst = fact.TryInstruction();
			if (inst == nullptr || inst->GetOpcode() != ValueOpcode::Phi || inst->Parent() != header) continue;
			const auto incoming = Incoming(*inst, from).Resolve();
			if (incoming.IsEmpty()) continue;
			if (incoming.IsImmediate()) {
				if (incoming.GetType() == Type::U1 && !incoming.U1()) return nullptr;
				continue;
			}
			if (std::ranges::find(m_facts, incoming) == m_facts.end()) extra.push_back(incoming);
		}
		if (extra.empty()) return this;
		auto& child = m_edges[{header, from}];
		if (!child) {
			child          = std::make_unique<Evaluator>(m_program, m_order, m_store, Value {});
			child->m_facts = m_facts;
			child->m_reach  = m_reach;
			child->m_target = m_target;
			for (const auto fact: extra) child->AddFact(fact);
		}
		return child.get();
	}

	void AddFact(Value value) {
		value = value.Resolve();
		if (value.IsImmediate() || std::ranges::find(m_facts, value) != m_facts.end()) return;
		m_facts.push_back(value);
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) return;
		if (inst->GetOpcode() == ValueOpcode::LogicalAnd) {
			AddFact(inst->Arg(0));
			AddFact(inst->Arg(1));
		} else if (inst->GetOpcode() == ValueOpcode::ConditionRef) {
			AddFact(inst->Arg(0));
		} else if (inst->GetOpcode() == ValueOpcode::Phi && inst->Parent() != nullptr && inst->Parent()->terminator.loop_header) {
			const auto at = m_order.Of(inst->Parent());
			for (size_t index = 0; index < inst->NumArgs(); ++index) {
				if (m_order.Of(inst->PhiBlock(index)) < at) AddFact(inst->Arg(index));
			}
		}
	}

	uint32_t Carried(const Inst& lo, const Inst& hi) {
		return m_store.Of(m_store.Atomic(Kind::Opaque, 64, {reinterpret_cast<uintptr_t>(&hi)}, &lo), 64);
	}

	uint32_t Opaque(const Inst& inst, uint32_t width) { return m_store.Of(m_store.Atomic(Kind::Opaque, width, {}, &inst), width); }

	static FForm Empty() {
		FForm form;
		form.fill(None);
		return form;
	}

	static FForm Single(uint32_t slot, uint32_t value) {
		auto form  = Empty();
		form[slot] = value;
		return form;
	}

	static std::vector<FForm> Limit(std::vector<FForm> forms) {
		std::vector<FForm> unique;
		for (const auto& form: forms) {
			if (std::ranges::find(unique, form) == unique.end()) unique.push_back(form);
		}
		if (unique.size() > MaxChoices * 2) unique.resize(MaxChoices * 2);
		return unique;
	}

	static std::vector<FForm> Merge(const std::vector<FForm>& a, const std::vector<FForm>& b) {
		std::vector<FForm> result;
		for (const auto& x: a) {
			for (const auto& y: b) {
				FForm sum   = x;
				bool  clash = false;
				for (uint32_t slot = 0; slot < 7; ++slot) {
					if (y[slot] == None) continue;
					clash      = clash || sum[slot] != None;
					sum[slot] = y[slot];
				}
				if (!clash) result.push_back(sum);
			}
		}
		return Limit(std::move(result));
	}

	static std::vector<FForm> Product(const std::vector<FForm>& a, const std::vector<FForm>& b) {
		const auto world = [](const FForm& form) -> std::optional<uint32_t> {
			std::optional<uint32_t> found;
			for (uint32_t slot = 0; slot < 7; ++slot) {
				if (form[slot] == None) continue;
				if (slot == 6 || form[slot] != One || found) return std::nullopt;
				found = slot;
			}
			return found;
		};
		const auto scalar = [](const FForm& form) -> std::optional<uint32_t> {
			for (uint32_t slot = 0; slot < 6; ++slot) {
				if (form[slot] != None) return std::nullopt;
			}
			return form[6] != None ? std::optional(form[6]) : std::nullopt;
		};
		std::vector<FForm> result;
		for (const auto& x: a) {
			for (const auto& y: b) {
				if (const auto k = world(x), s = scalar(y); k && s) result.push_back(Single(*k, *s));
				if (const auto k = world(y), s = scalar(x); k && s) result.push_back(Single(*k, *s));
			}
		}
		return Limit(std::move(result));
	}

	void Flatten(Value value, std::vector<Value>& leaves, uint32_t depth) {
		value            = value.Resolve();
		const auto* inst = value.TryInstruction();
		if (inst != nullptr && depth < 8) {
			if (inst->GetOpcode() == ValueOpcode::IAdd32) {
				Flatten(inst->Arg(0), leaves, depth + 1);
				Flatten(inst->Arg(1), leaves, depth + 1);
				return;
			}
			if (inst->GetOpcode() == ValueOpcode::SelectU32 && !CarryOf(value)) {
				if (const auto pick = Decide(inst->Arg(0))) {
					Flatten(inst->Arg(*pick ? 1 : 2), leaves, depth + 1);
					return;
				}
			}
		}
		leaves.push_back(value);
	}

	const Inst* CarryOf(Value value) const {
		const auto* select = ProducerOf(value, ValueOpcode::SelectU32);
		if (select == nullptr || ImmediateU32(select->Arg(1)) != 1u || ImmediateU32(select->Arg(2)) != 0u) return nullptr;
		Value condition = select->Arg(0);
		for (uint32_t depth = 0; depth < 4; ++depth) {
			const auto* both = ProducerOf(condition, ValueOpcode::LogicalAnd);
			if (both == nullptr) break;
			if (Decide(both->Arg(0)) == true) condition = both->Arg(1);
			else if (Decide(both->Arg(1)) == true) condition = both->Arg(0);
			else return nullptr;
		}
		const auto* compare = condition.Resolve().TryInstruction();
		if (compare == nullptr) return nullptr;
		const bool less = compare->GetOpcode() == ValueOpcode::ULessThan32;
		if (!less && compare->GetOpcode() != ValueOpcode::UGreaterThan32) return nullptr;
		const auto* sum = ProducerOf(compare->Arg(less ? 0 : 1), ValueOpcode::IAdd32);
		const auto term = compare->Arg(less ? 1 : 0).Resolve();
		return sum != nullptr && (sum->Arg(0).Resolve() == term || sum->Arg(1).Resolve() == term) ? sum : nullptr;
	}

	std::optional<uint32_t> JoinedPhi(const Inst& low, const Inst& high) {
		std::optional<uint32_t> result;
		for (size_t index = 0; index < low.NumArgs(); ++index) {
			if (Unreached(low, index, &high)) continue;
			const auto lower = Word(low.Arg(index));
			const auto upper = Word(Incoming(high, low.PhiBlock(index)));
			if (lower.size() != 1 || upper.size() != 1) return std::nullopt;
			const auto wide = m_store.Join(lower.front(), upper.front());
			if (result && *result != wide) return std::nullopt;
			result = wide;
		}
		return result;
	}

	std::vector<LiftResult> Lift(Value lo, uint32_t depth, const std::vector<Value>& leaves, bool unique_high) {
		lo = lo.Resolve();
		std::vector<LiftResult> result;
		const auto              zero = m_store.Constant(32, 0);
		if (const auto constant = ImmediateU32(lo)) return {{m_store.Constant(64, *constant), zero, {}}};
		const auto* inst = lo.TryInstruction();
		if (inst == nullptr || depth > 12) return {};
		switch (inst->GetOpcode()) {
			case ValueOpcode::IAdd32: {
				const auto left = Lift(inst->Arg(0), depth + 1, leaves, unique_high), right = Lift(inst->Arg(1), depth + 1, leaves, unique_high);
				for (size_t diagonal = 0; diagonal + 1 < left.size() + right.size(); ++diagonal) {
					for (size_t i = 0; i <= diagonal && i < left.size(); ++i) {
						if (diagonal - i >= right.size()) continue;
						const auto& a = left[i];
						const auto& b = right[diagonal - i];
						LiftResult sum {m_store.Add(a.form, b.form), m_store.Add(a.expected, b.expected), a.adds, a.products};
						sum.adds.insert(sum.adds.end(), b.adds.begin(), b.adds.end());
						sum.products.insert(sum.products.end(), b.products.begin(), b.products.end());
						sum.adds.push_back(inst);
						result.push_back(std::move(sum));
						if (result.size() >= MaxChoices) return result;
					}
				}
				return result;
			}
			case ValueOpcode::ShiftLeftLogical32: {
				const auto shift = ImmediateU32(inst->Arg(1));
				if (!shift || *shift == 0 || *shift >= 32) break;
				const auto right = static_cast<uint64_t>(ValueOpcode::ShiftRightLogical32);
				for (const auto word: Word(inst->Arg(0))) {
					auto        inner = static_cast<uint64_t>(word);
					uint32_t    total = 32u - *shift;
					const auto* cut   = m_store.OpOf(word, right);
					if (cut != nullptr && cut->args.size() == 3 && (cut->args[2] & Literal) != 0 && (cut->args[1] & Literal) == 0 &&
					    (cut->args[2] & ~Literal) + total < 32u) {
						inner = cut->args[1];
						total += static_cast<uint32_t>(cut->args[2] & ~Literal);
					}
					result.push_back({m_store.Scale(m_store.Widen(word), 1ull << *shift), m_store.Op(32, {right, inner, Literal | total}), {}});
				}
				break;
			}
			case ValueOpcode::IMul32:
				for (uint32_t side = 0; side < 2; ++side) {
					const auto factor = ImmediateU32(inst->Arg(side));
					if (!factor) continue;
					for (const auto word: Word(inst->Arg(1 - side))) {
						result.push_back({m_store.Scale(m_store.Widen(word), *factor), m_store.Constant(32, 0), {}, {inst}});
					}
				}
				break;
			case ValueOpcode::ReadConstBuffer:
				for (const auto wide: ScalarBufferLoads(*inst, 8)) {
					result.push_back({wide, m_store.Hi(wide), {}});
				}
				break;
			case ValueOpcode::LoadAddressU32:
				for (const auto address: Address(*inst)) {
					const auto wide = m_store.Load(address, 8);
					result.push_back({wide, m_store.Hi(wide), {}});
				}
				break;
			case ValueOpcode::GetUserData: {
				const auto reg  = static_cast<uint64_t>(inst->Arg(0).ScalarRegister());
				const auto wide = m_store.Of(m_store.Atomic(Kind::Pointer, 64, {reg}), 64);
				result.push_back({wide, m_store.Hi(wide), {}});
				result.push_back({wide,
				                  m_store.Op(32, {static_cast<uint64_t>(ValueOpcode::BitwiseAnd32), m_store.Hi(wide), Literal | 0xffffu}),
				                  {}});
				break;
			}
			case ValueOpcode::CompositeExtractU64:
				if (ImmediateU32(inst->Arg(1)) == 0u) {
					for (const auto wide: Wide(inst->Arg(0))) result.push_back({wide, m_store.Hi(wide), {}});
				}
				break;
			case ValueOpcode::SelectU32: {
				if (CarryOf(lo)) break;
				if (const auto pick = Decide(inst->Arg(0))) return Lift(inst->Arg(*pick ? 1 : 2), depth + 1, leaves, unique_high);
				result = Lift(inst->Arg(1), depth + 1, leaves, unique_high);
				for (auto& other: Lift(inst->Arg(2), depth + 1, leaves, unique_high)) result.push_back(std::move(other));
				if (result.size() > MaxChoices) result.resize(MaxChoices);
				return result;
			}
			case ValueOpcode::BitCastF32U32:
			case ValueOpcode::BitCastU32F32:
			case ValueOpcode::ReadFirstLane: return Lift(inst->Arg(0), depth + 1, leaves, unique_high);
			case ValueOpcode::Phi:
				if (!m_order.Carried(*inst)) {
					if (!unique_high) break;
					for (const auto leaf: leaves) {
						const auto* high = ProducerOf(leaf, ValueOpcode::Phi);
						if (high == nullptr || high == inst || high->Parent() != inst->Parent() || m_order.Carried(*high)) continue;
						if (const auto wide = JoinedPhi(*inst, *high)) result.push_back({*wide, m_store.Hi(*wide), {}});
					}
					break;
				}
				for (const auto leaf: leaves) {
					const auto* high = leaf.Resolve().TryInstruction();
					if (high == nullptr || high == inst || !m_order.Carried(*high) || high->Parent() != inst->Parent()) continue;
					for (const auto word: Word(leaf)) result.push_back({Carried(*inst, *high), word, {}});
				}
				break;
			default: break;
		}
		for (const auto word: Word(lo)) result.push_back({m_store.Widen(word), zero, {}});
		if (result.size() > MaxChoices) result.resize(MaxChoices);
		return result;
	}

	Choices OpOf(const Inst& inst, uint32_t width) {
		std::vector<Key> keys {{static_cast<uint64_t>(inst.GetOpcode())}};
		for (size_t index = 0; index < inst.NumArgs(); ++index) {
			const auto arg = inst.Arg(index).Resolve();
			Choices    options;
			if (arg.IsImmediate()) {
				if (arg.GetType() == Type::U32) {
					for (auto& key: keys) key.push_back(Literal | arg.U32());
					continue;
				}
				if (arg.GetType() == Type::U64) {
					const auto operand = (arg.U64() & Literal) != 0 ? m_store.Constant(64, arg.U64()) : Literal | arg.U64();
					for (auto& key: keys) key.push_back(operand);
					continue;
				}
				for (auto& key: keys) key.push_back(Literal);
				continue;
			}
			const auto* operand = arg.TryInstruction();
			options = operand != nullptr && TypeOf(operand->GetOpcode()) == Type::U64 ? Wide(arg)
			          : operand != nullptr && TypeOf(operand->GetOpcode()) == Type::U1 ? Choices {Opaque(*operand, 1)}
			                                                                           : Word(arg);
			if (options.empty()) return {Opaque(inst, width)};
			std::vector<Key> next;
			for (const auto& key: keys) {
				for (const auto option: options) {
					auto extended = key;
					extended.push_back(option);
					next.push_back(std::move(extended));
					if (next.size() >= MaxChoices) break;
				}
				if (next.size() >= MaxChoices) break;
			}
			keys = std::move(next);
		}
		Choices result;
		for (auto& key: keys) result.push_back(m_store.OpVec(width, std::move(key)));
		return result;
	}

	template <typename Fn>
	Choices Combine(Value a, Value b, Fn&& fn) {
		Choices result;
		for (const auto x: Word(a)) {
			for (const auto y: Word(b)) result.push_back(fn(x, y));
		}
		Cap(result);
		return result;
	}

	Choices WordOf(const Inst& inst) {
		switch (inst.GetOpcode()) {
			case ValueOpcode::GetUserData:
				return {m_store.Of(m_store.Atomic(Kind::Word, 32, {static_cast<uint64_t>(inst.Arg(0).ScalarRegister())}), 32)};
			case ValueOpcode::BitCastF32U32:
			case ValueOpcode::BitCastU32F32:
			case ValueOpcode::ReadFirstLane:
			case ValueOpcode::ReadLane: return Word(inst.Arg(0));
			case ValueOpcode::SelectU32: {
				if (const auto pick = Decide(inst.Arg(0))) return Word(inst.Arg(*pick ? 1 : 2));
				if (ImmediateU32(inst.Arg(1)) && ImmediateU32(inst.Arg(2))) return OpOf(inst, 32);
				auto result = Word(inst.Arg(1));
				Append(result, Word(inst.Arg(2)));
				return result;
			}
			case ValueOpcode::Phi: {
				if (m_order.Carried(inst)) return {Opaque(inst, 32)};
				Choices result;
				for (size_t index = 0; index < inst.NumArgs(); ++index) {
					if (!Unreached(inst, index)) Append(result, Word(inst.Arg(index)));
				}
				return result;
			}
			case ValueOpcode::IAdd32: return Combine(inst.Arg(0), inst.Arg(1), [&](uint32_t x, uint32_t y) { return m_store.Add(x, y); });
			case ValueOpcode::ISub32:
				return Combine(inst.Arg(0), inst.Arg(1), [&](uint32_t x, uint32_t y) { return m_store.Add(x, y, ~0ull); });
			case ValueOpcode::IMul32:
				for (uint32_t side = 0; side < 2; ++side) {
					if (const auto factor = ImmediateU32(inst.Arg(side))) {
						Choices result;
						for (const auto x: Word(inst.Arg(1 - side))) result.push_back(m_store.Scale(x, *factor));
						return result;
					}
				}
				return OpOf(inst, 32);
			case ValueOpcode::ShiftLeftLogical32:
				if (const auto shift = ImmediateU32(inst.Arg(1)); shift && *shift < 32u) {
					Choices result;
					for (const auto x: Word(inst.Arg(0))) result.push_back(m_store.Scale(x, 1ull << *shift));
					return result;
				}
				return OpOf(inst, 32);
			case ValueOpcode::CompositeExtractU64: {
				const auto part = ImmediateU32(inst.Arg(1));
				if (!part || *part > 1u) return {Opaque(inst, 32)};
				Choices result;
				for (const auto wide: Wide(inst.Arg(0))) result.push_back(*part == 0 ? m_store.Lo(wide) : m_store.Hi(wide));
				return result;
			}
			case ValueOpcode::LoadAddressU32: {
				Choices result;
				for (const auto address: Address(inst)) result.push_back(m_store.Load(address, 4));
				return result.empty() ? Choices {Opaque(inst, 32)} : result;
			}
			case ValueOpcode::ReadConstBuffer: {
				auto result = ScalarBufferLoads(inst, 4);
				return result.empty() ? Choices {Opaque(inst, 32)} : result;
			}
			case ValueOpcode::LoadBufferU32: {
				auto result = LoadedBufferWord(inst, 0);
				return result.empty() ? Choices {RuntimeBufferWord(inst)} : result;
			}
			case ValueOpcode::CompositeExtractU32x2:
			case ValueOpcode::CompositeExtractU32x3:
			case ValueOpcode::CompositeExtractU32x4: {
				const auto* load      = inst.Arg(0).Resolve().TryInstruction();
				const auto  component = ImmediateU32(inst.Arg(1));
				if (load == nullptr || !component || !LoadsBufferWords(*load)) return {Opaque(inst, 32)};
				auto result = LoadedBufferWord(*load, *component);
				return result.empty() ? Choices {Opaque(inst, 32)} : result;
			}
			case ValueOpcode::BitwiseAnd32:
			case ValueOpcode::BitwiseOr32:
			case ValueOpcode::BitwiseXor32:
			case ValueOpcode::ShiftRightLogical32:
			case ValueOpcode::ShiftRightArithmetic32:
			case ValueOpcode::BitFieldUExtract:
			case ValueOpcode::BitFieldSExtract:
			case ValueOpcode::UMin32:
			case ValueOpcode::UMax32: return OpOf(inst, 32);
			default: return {Opaque(inst, 32)};
		}
	}

	Choices WideOf(const Inst& inst) {
		switch (inst.GetOpcode()) {
			case ValueOpcode::CompositeConstructU64: return Pair(inst.Arg(0), inst.Arg(1));
			case ValueOpcode::ShiftLeftLogical64:
				if (const auto shift = ImmediateU32(inst.Arg(1)); shift && *shift < 64u) {
					Choices result;
					for (const auto x: Wide(inst.Arg(0))) result.push_back(m_store.Scale(x, 1ull << *shift));
					return result;
				}
				return OpOf(inst, 64);
			case ValueOpcode::IAdd64:
			case ValueOpcode::ISub64: {
				Choices result;
				for (const auto x: Wide(inst.Arg(0))) {
					for (const auto y: Wide(inst.Arg(1))) {
						result.push_back(m_store.Add(x, y, inst.GetOpcode() == ValueOpcode::IAdd64 ? 1ull : ~0ull));
					}
				}
				return result;
			}
			case ValueOpcode::BitCastU64F64: return Wide(inst.Arg(0));
			case ValueOpcode::Phi: {
				if (m_order.Carried(inst)) return {Opaque(inst, 64)};
				Choices result;
				for (size_t index = 0; index < inst.NumArgs(); ++index) {
					if (!Unreached(inst, index)) Append(result, Wide(inst.Arg(index)));
				}
				return result;
			}
			case ValueOpcode::BitwiseAnd64:
			case ValueOpcode::ShiftRightLogical64: return OpOf(inst, 64);
			default: return {Opaque(inst, 64)};
		}
	}

	const Program&                                  m_program;
	const Order&                                    m_order;
	Store&                                          m_store;
	std::vector<Value>                              m_facts;
	SmallPtrSet<const Inst*, 8>                               m_busy;
	FlatPtrMap<const Inst*, Choices, 16>                      m_words;
	FlatPtrMap<const Inst*, Choices, 16>                      m_wides;
	FlatPtrMap<const Inst*, std::vector<FForm>, 8>            m_floats;
	FlatPtrMap<const Inst*, std::unique_ptr<Evaluator>, 4>    m_given;
	FlatPairMap<const Block*, const Block*, std::unique_ptr<Evaluator>, 4> m_edges;
	const EdgeReach*                                m_reach  = nullptr;
	const Block*                                    m_target = nullptr;
};

struct Source {
	uint32_t              user_sgpr     = 0;
	uint32_t              header_offset = 0;
	uint32_t              header_vsharp = 0xffffffffu;
	std::vector<uint32_t> program;

	bool operator==(const Source&) const = default;
};

const Atom* UserTablePointer(const Store& store, const Atom& base) {
	if (base.kind == Kind::Pointer) return &base;
	if (base.kind != Kind::Op || base.args.size() != 2 || base.args[0] != DwordBase) return nullptr;
	const auto atom = store.AtomOf(static_cast<uint32_t>(base.args[1]));
	return atom && store.A(*atom).kind == Kind::Pointer ? &store.A(*atom) : nullptr;
}

class HeaderProgramWriter {
public:
	explicit HeaderProgramWriter(const Store& store): m_store(store) {}

	std::optional<std::vector<uint32_t>> Write(const IR::Atom& load) {
		if (!Address(load, 0) || !ValidHeaderProgram(m_program, 16)) return std::nullopt;
		return std::move(m_program);
	}

private:
	void Emit(HeaderOp op, std::initializer_list<uint32_t> args = {}) {
		m_program.push_back(static_cast<uint32_t>(op));
		m_program.insert(m_program.end(), args);
	}

	void Constant(uint64_t value) { Emit(HeaderOp::Const, {static_cast<uint32_t>(value), static_cast<uint32_t>(value >> 32u)}); }

	bool Form(uint32_t id, uint32_t depth) {
		if (depth > 24 || m_program.size() > MaxRayQueryHeaderProgramSize) return false;
		const auto& form  = m_store.F(id);
		bool        first = true;
		if (form.constant != 0 || form.terms.empty()) {
			Constant(form.constant);
			first = false;
		}
		for (const auto& [atom, scale]: form.terms) {
			if (!Atom(atom, depth + 1)) return false;
			if (scale != 1) Emit(HeaderOp::Mul, {static_cast<uint32_t>(scale), static_cast<uint32_t>(scale >> 32u)});
			if (!first) Emit(HeaderOp::Add);
			first = false;
		}
		if (form.width == 32) Emit(HeaderOp::Mask, {32});
		return true;
	}

	bool Address(const IR::Atom& load, uint32_t depth) {
		const auto checked = static_cast<uint32_t>(load.args[2]);
		if (checked == None) return Form(static_cast<uint32_t>(load.args[0]), depth);
		if (checked == One) return false;
		const auto& args = m_store.OpOf(checked, ScalarBuffer)->args;
		for (size_t i = 1; i < args.size(); ++i) {
			if (!Form(static_cast<uint32_t>(args[i]), depth)) return false;
		}
		Emit(HeaderOp::ScalarBuffer, {static_cast<uint32_t>(load.args[1])});
		return true;
	}

	bool Operand(uint64_t arg, uint32_t depth) {
		if ((arg & Literal) != 0) {
			Constant(arg & ~Literal);
			return true;
		}
		return Form(static_cast<uint32_t>(arg), depth);
	}

	bool Atom(uint32_t id, uint32_t depth) {
		const auto& a = m_store.A(id);
		switch (a.kind) {
			case Kind::Word: Emit(HeaderOp::User, {static_cast<uint32_t>(a.args[0])}); return true;
			case Kind::Pointer:
				Emit(HeaderOp::User, {static_cast<uint32_t>(a.args[0])});
				Emit(HeaderOp::User, {static_cast<uint32_t>(a.args[0]) + 1u});
				Emit(HeaderOp::Join);
				return true;
			case Kind::Load:
				if (!Address(a, depth)) return false;
				Emit(HeaderOp::Load, {static_cast<uint32_t>(a.args[1])});
				return true;
			case Kind::Half:
				if (!Form(static_cast<uint32_t>(a.args[0]), depth)) return false;
				if (a.args[1] == 0) {
					Emit(HeaderOp::Mask, {32});
				} else {
					Emit(HeaderOp::Hi);
				}
				return true;
			case Kind::Join:
				if (!Form(static_cast<uint32_t>(a.args[0]), depth) || !Form(static_cast<uint32_t>(a.args[1]), depth)) return false;
				Emit(HeaderOp::Join);
				return true;
			case Kind::Opaque:
				if (a.width != 32 || a.args.size() != 1 || a.inst == nullptr || a.inst->GetOpcode() != ValueOpcode::LoadBufferU32) return false;
				if (!Form(static_cast<uint32_t>(a.args[0]), depth)) return false;
				Emit(HeaderOp::Load, {4});
				return true;
			case Kind::Op: return Op(a, depth);
		}
		return false;
	}

	bool Op(const IR::Atom& a, uint32_t depth) {
		const auto opcode = a.args[0];
		if (opcode == Zext && a.args.size() == 2) return Form(static_cast<uint32_t>(a.args[1]), depth);
		if (opcode == DwordBase && a.args.size() == 2) {
			if (!Form(static_cast<uint32_t>(a.args[1]), depth)) return false;
			Constant(~uint64_t {3});
			Emit(HeaderOp::And);
			return true;
		}
		if (opcode == Base48 && a.args.size() == 2) {
			if (!Form(static_cast<uint32_t>(a.args[1]), depth)) return false;
			Emit(HeaderOp::Mask, {48});
			return true;
		}
		if (opcode == BufferRecord && a.args.size() == 6) {
			for (size_t index = 1; index < 6; ++index) {
				if (!Form(static_cast<uint32_t>(a.args[index]), depth)) return false;
			}
			Emit(HeaderOp::Record);
			return true;
		}
		struct Mapping {
			ValueOpcode op;
			HeaderOp    header;
			uint32_t    arity;
			uint32_t    width;
		};
		static constexpr std::array Mappings {
		    Mapping {ValueOpcode::BitwiseAnd32, HeaderOp::And, 2, 0},       Mapping {ValueOpcode::BitwiseOr32, HeaderOp::Or, 2, 0},
		    Mapping {ValueOpcode::BitwiseXor32, HeaderOp::Xor, 2, 0},       Mapping {ValueOpcode::UMin32, HeaderOp::UMin, 2, 0},
		    Mapping {ValueOpcode::UMax32, HeaderOp::UMax, 2, 0},            Mapping {ValueOpcode::BitwiseAnd64, HeaderOp::And, 2, 0},
		    Mapping {ValueOpcode::ShiftRightLogical32, HeaderOp::Shr, 2, 32}, Mapping {ValueOpcode::ShiftRightLogical64, HeaderOp::Shr, 2, 64},
		    Mapping {ValueOpcode::ShiftLeftLogical64, HeaderOp::Shl, 2, 64},  Mapping {ValueOpcode::BitFieldUExtract, HeaderOp::Bfe, 3, 0},
		};
		const auto at = std::ranges::find_if(Mappings, [&](const Mapping& m) { return static_cast<uint64_t>(m.op) == opcode; });
		if (at == Mappings.end() || a.args.size() != at->arity + 1u) return false;
		for (size_t index = 1; index < a.args.size(); ++index) {
			if (!Operand(a.args[index], depth)) return false;
		}
		if (at->width != 0) {
			Emit(at->header, {at->width});
		} else {
			Emit(at->header);
		}
		return true;
	}

	const Store&          m_store;
	std::vector<uint32_t> m_program;
};

std::optional<Source> NamedSourceOf(const Store& store, uint32_t form) {
	const auto atom = store.AtomOf(form);
	if (!atom) return std::nullopt;
	const auto& a = store.A(*atom);
	if (a.kind == Kind::Pointer) return Source {static_cast<uint32_t>(a.args[0]), ShaderInfo::UserDataRayQueryHeader};
	if (a.kind != Kind::Load || a.args[1] != 8) return std::nullopt;
	const auto& address = store.F(static_cast<uint32_t>(a.args[0]));
	if (address.terms.size() != 1 || address.terms[0].second != 1 || address.constant > 0xffffu) return std::nullopt;
	const auto& base = store.A(address.terms[0].first);
	const auto  at   = static_cast<uint32_t>(address.constant);
	if (const auto* user = UserTablePointer(store, base)) {
		return Source {static_cast<uint32_t>(user->args[0]), at, user == &base ? ShaderInfo::NoRayQuerySlot : ScalarRayQueryTable};
	}
	if (base.kind != Kind::Op || base.args.size() != 2 || base.args[0] != Base48) return std::nullopt;
	const auto inner = store.AtomOf(static_cast<uint32_t>(base.args[1]));
	if (!inner) return std::nullopt;
	const auto& vsharp = store.A(*inner);
	if (vsharp.kind == Kind::Pointer) {
		return Source {static_cast<uint32_t>(vsharp.args[0]), at, ShaderInfo::UserDataRayQueryVsharp};
	}
	if (vsharp.kind != Kind::Load || vsharp.args[1] != 8) return std::nullopt;
	const auto& table = store.F(static_cast<uint32_t>(vsharp.args[0]));
	if (table.terms.size() != 1 || table.terms[0].second != 1 || table.constant > 0xffffu) return std::nullopt;
	const auto& user = store.A(table.terms[0].first);
	const auto* pointer = UserTablePointer(store, user);
	if (pointer == nullptr) return std::nullopt;
	const auto offset = static_cast<uint32_t>(table.constant);
	return Source {static_cast<uint32_t>(pointer->args[0]), at, pointer == &user ? offset : ScalarRayQueryVsharpAt(offset)};
}

std::optional<Source> ProgramSourceOf(const Store& store, uint32_t form) {
	const auto atom = store.AtomOf(form);
	if (!atom) return std::nullopt;
	const auto& a = store.A(*atom);
	if (a.kind != Kind::Load || a.args[1] != 8) return std::nullopt;
	auto program = HeaderProgramWriter(store).Write(a);
	if (!program) return std::nullopt;
	return Source {0, 0, RayQueryHeaderProgram, std::move(*program)};
}

struct Record {
	bool     indexed = false;
	uint32_t key     = 0;
	uint64_t offset  = 0;
	uint32_t stride  = 0;
	uint32_t base    = 0;
	uint32_t node    = 0;
};

uint32_t RecordAddress(Store& store, uint32_t address) {
	const auto offset = store.F(address).constant;
	const auto* aligned = store.OpOf(store.Strip(address), DwordBase);
	if (aligned == nullptr) return address;
	auto record = store.F(static_cast<uint32_t>(aligned->args[1]));
	record.constant = (record.constant & ~uint64_t {3}) + offset;
	return store.Make(std::move(record));
}

std::optional<Record> RecordOf(Store& store, uint32_t address, uint32_t header) {
	address = RecordAddress(store, address);
	const auto form   = store.F(address);
	const auto top    = store.F(header);
	Record     record {.key = store.Strip(address), .offset = form.constant};
	auto       rest   = form.terms;
	for (const auto& term: top.terms) {
		const auto at = std::ranges::find(rest, term);
		if (at == rest.end()) return std::nullopt;
		rest.erase(at);
	}
	if (top.constant != 0) record.offset -= top.constant;
	if (rest.empty()) return record;
	if (rest.size() != 2) return std::nullopt;
	for (const auto& [atom, scale]: rest) {
		const auto& a = store.A(atom);
		if (a.kind == Kind::Load && a.args[1] == 8 && scale == 1) {
			const auto at = RecordAddress(store, static_cast<uint32_t>(a.args[0]));
			const auto offset = store.F(at).constant;
			if (store.Strip(at) != header || offset < top.constant) return std::nullopt;
			record.base = static_cast<uint32_t>(offset - top.constant);
			continue;
		}
		if (a.kind == Kind::Op && a.args.size() == 3 && a.args[0] == static_cast<uint64_t>(ValueOpcode::ShiftRightLogical32) &&
		    a.args[2] == (Literal | 3u) && scale >= 128u && scale <= 224u && scale % 32u == 0) {
			record.stride = static_cast<uint32_t>(scale);
			record.node   = static_cast<uint32_t>(a.args[1]);
			continue;
		}
		return std::nullopt;
	}
	if (record.stride == 0) return std::nullopt;
	record.indexed = true;
	return record;
}

std::optional<Blas> BlasOf(Store& store, uint32_t form) {
	if (const auto atom = store.AtomOf(form)) {
		const auto& a = store.A(*atom);
		if (a.kind == Kind::Load && a.args[1] == 8) return Blas {static_cast<uint32_t>(a.args[0]), false};
		return std::nullopt;
	}
	const auto& f = store.F(form);
	if (f.constant != 0 || f.terms.size() != 1 || f.terms[0].second != 8) return std::nullopt;
	const auto& join = store.A(f.terms[0].first);
	if (join.kind != Kind::Join) return std::nullopt;
	const auto low  = store.AtomOf(static_cast<uint32_t>(join.args[0]));
	const auto* cut = store.OpOf(static_cast<uint32_t>(join.args[1]), static_cast<uint64_t>(ValueOpcode::BitwiseAnd32));
	if (!low || cut == nullptr || cut->args.size() != 3) return std::nullopt;
	const bool mask_last = cut->args[2] == (Literal | 0x3fffffu) && (cut->args[1] & Literal) == 0;
	const bool mask_first = cut->args[1] == (Literal | 0x3fffffu) && (cut->args[2] & Literal) == 0;
	if (!mask_last && !mask_first) return std::nullopt;
	const auto high = store.AtomOf(static_cast<uint32_t>(cut->args[mask_last ? 1 : 2]));
	const auto& l   = store.A(*low);
	if (!high || l.kind != Kind::Load || l.args[1] != 4) return std::nullopt;
	const auto& h = store.A(*high);
	if (h.kind != Kind::Load || h.args[1] != 4 || h.args[0] != store.Add(static_cast<uint32_t>(l.args[0]), store.Constant(64, 4))) {
		return std::nullopt;
	}
	return Blas {static_cast<uint32_t>(l.args[0]), true};
}

struct Site {
	Inst*              bvh        = nullptr;
	const Inst*        descriptor = nullptr;
	const Inst*        address    = nullptr;
	uint32_t           words      = 1;
	Choices            bases;
	std::vector<Value> nodes;
	bool               top        = false;
	std::vector<Blas>  blases;
};

using Assumed = std::vector<std::pair<Value, bool>>;

std::optional<bool> TypeHolds(Value condition, uint32_t type, const Assumed& assumed, uint32_t depth = 0);

std::optional<uint32_t> TypedWord(Value value, uint32_t type, const Assumed& assumed, uint32_t depth = 0) {
	value = value.Resolve();
	if (const auto constant = ImmediateU32(value)) return constant;
	const auto* inst = value.TryInstruction();
	if (inst == nullptr || depth > 24) return std::nullopt;
	const auto arg = [&](size_t index) { return TypedWord(inst->Arg(index), type, assumed, depth + 1); };
	switch (inst->GetOpcode()) {
		case ValueOpcode::BitwiseAnd32: {
			for (uint32_t side = 0; side < 2; ++side) {
				if (ImmediateU32(inst->Arg(side)) == 7u && !ImmediateU32(inst->Arg(1 - side))) return type;
			}
			const auto a = arg(0), b = arg(1);
			if (a == 0u || b == 0u) return 0u;
			return a && b ? std::optional(*a & *b) : std::nullopt;
		}
		case ValueOpcode::BitwiseOr32: {
			const auto a = arg(0), b = arg(1);
			return a && b ? std::optional(*a | *b) : std::nullopt;
		}
		case ValueOpcode::BitwiseNot32: {
			const auto a = arg(0);
			return a ? std::optional(~*a) : std::nullopt;
		}
		case ValueOpcode::IAdd32: {
			const auto a = arg(0), b = arg(1);
			return a && b ? std::optional(*a + *b) : std::nullopt;
		}
		case ValueOpcode::ShiftRightLogical32:
		case ValueOpcode::ShiftLeftLogical32: {
			const auto a = arg(0), b = arg(1);
			if (a == 0u) return 0u;
			if (!a || !b || *b >= 32u) return std::nullopt;
			return inst->GetOpcode() == ValueOpcode::ShiftRightLogical32 ? *a >> *b : *a << *b;
		}
		case ValueOpcode::SelectU32: {
			if (const auto pick = TypeHolds(inst->Arg(0), type, assumed, depth + 1)) return arg(*pick ? 1 : 2);
			const auto a = arg(1), b = arg(2);
			return a && a == b ? a : std::nullopt;
		}
		case ValueOpcode::CompositeExtractU32x4: {
			const auto* ballot = ProducerOf(inst->Arg(0), ValueOpcode::Ballot);
			if (ballot != nullptr && TypeHolds(ballot->Arg(0), type, assumed, depth + 1) == false) return 0u;
			return std::nullopt;
		}
		default: return std::nullopt;
	}
}

std::optional<bool> TypeHolds(Value condition, uint32_t type, const Assumed& assumed, uint32_t depth) {
	condition = condition.Resolve();
	if (condition.IsImmediate()) return condition.GetType() == Type::U1 ? std::optional(condition.U1()) : std::nullopt;
	for (const auto& [value, holds]: assumed) {
		if (value == condition) return holds;
	}
	for (const auto& [value, holds]: assumed) {
		if (!holds) continue;
		std::vector<Value> pending {value};
		for (size_t at = 0; at < pending.size() && at < 64; ++at) {
			const auto* both = pending[at].Resolve().TryInstruction();
			if (both == nullptr) continue;
			if (both->GetOpcode() == ValueOpcode::LogicalAnd || both->GetOpcode() == ValueOpcode::ConditionRef) {
				for (size_t index = 0; index < both->NumArgs(); ++index) {
					if (both->Arg(index).Resolve() == condition) return true;
					pending.push_back(both->Arg(index));
				}
			}
		}
	}
	const auto* inst = condition.TryInstruction();
	if (inst == nullptr || depth > 24) return std::nullopt;
	const auto op = inst->GetOpcode();
	const auto sub = [&](size_t index) { return TypeHolds(inst->Arg(index), type, assumed, depth + 1); };
	switch (op) {
		case ValueOpcode::ConditionRef: return sub(0);
		case ValueOpcode::LogicalNot: {
			const auto inner = sub(0);
			return inner ? std::optional(!*inner) : std::nullopt;
		}
		case ValueOpcode::LogicalAnd: {
			const auto a = sub(0), b = sub(1);
			if (a == false || b == false) return false;
			if (a && b) return true;
			return std::nullopt;
		}
		case ValueOpcode::LogicalOr: {
			const auto a = sub(0), b = sub(1);
			if (a == true || b == true) return true;
			if (a && b) return false;
			return std::nullopt;
		}
		case ValueOpcode::SelectU1: {
			if (const auto pick = sub(0)) return sub(*pick ? 1 : 2);
			const auto a = sub(1), b = sub(2);
			return a && a == b ? a : std::nullopt;
		}
		case ValueOpcode::IEqual32:
		case ValueOpcode::INotEqual32:
		case ValueOpcode::ULessThan32:
		case ValueOpcode::ULessThanEqual32:
		case ValueOpcode::UGreaterThan32:
		case ValueOpcode::UGreaterThanEqual32: break;
		default: return std::nullopt;
	}
	const auto a = TypedWord(inst->Arg(0), type, assumed, depth + 1), b = TypedWord(inst->Arg(1), type, assumed, depth + 1);
	if (!a || !b) return std::nullopt;
	switch (op) {
		case ValueOpcode::IEqual32: return *a == *b;
		case ValueOpcode::INotEqual32: return *a != *b;
		case ValueOpcode::ULessThan32: return *a < *b;
		case ValueOpcode::ULessThanEqual32: return *a <= *b;
		case ValueOpcode::UGreaterThan32: return *a > *b;
		default: return *a >= *b;
	}
}

std::optional<uint32_t> TypesWhere(Value condition, bool wanted, const Assumed& assumed = {}) {
	uint32_t types = 0;
	for (uint32_t type = 0; type < 8; ++type) {
		if (TypeHolds(condition, type, assumed) == wanted) types |= 1u << type;
	}
	return types != 0 && types != 0xffu ? std::optional(types) : std::nullopt;
}

std::optional<uint32_t> EdgeTypes(const Block* to, const Block* from) {
	for (uint32_t depth = 0; depth < 6 && from != nullptr; ++depth) {
		if (from->terminator.kind == CFG::TerminatorKind::ConditionalBranch && from->terminator.true_block != from->terminator.false_block) {
			if (const auto types = TypesWhere(from->condition, to == from->terminator.true_block)) return types;
		}
		const auto preds = from->ImmPredecessors();
		if (preds.size() != 1) return std::nullopt;
		to   = from;
		from = preds[0];
	}
	return std::nullopt;
}

Block* EnclosingLoop(const Program& program, const Order& order, const Block* block) {
	const auto at = order.Of(block);
	for (auto header = at; header-- > 0;) {
		const auto& term = program.blocks[header]->terminator;
		if (term.loop_header && term.continue_block != nullptr && order.Of(term.continue_block) >= at) {
			return program.blocks[header];
		}
	}
	return nullptr;
}

Block* OutermostLoop(const Program& program, const Order& order, const Block* block) {
	Block* loop = EnclosingLoop(program, order, block);
	while (loop != nullptr) {
		const auto at    = order.Of(loop);
		const auto end   = order.Of(loop->terminator.continue_block);
		Block*     outer = nullptr;
		for (auto header = at; header-- > 0 && outer == nullptr;) {
			const auto& term = program.blocks[header]->terminator;
			if (term.loop_header && term.continue_block != nullptr && order.Of(term.continue_block) >= end) {
				outer = program.blocks[header];
			}
		}
		if (outer == nullptr) break;
		loop = outer;
	}
	return loop;
}

std::vector<std::pair<Value, uint32_t>> NodeSources(const Evaluator& ev, const std::vector<Value>& starts) {
	std::vector<std::pair<Value, uint32_t>> found;
	SmallPtrSet<const Inst*, 16>            seen;
	std::vector<std::pair<Value, uint32_t>> queue;
	for (const auto start: starts) queue.emplace_back(start, 0);
	for (size_t at = 0; at < queue.size() && at < 8192; ++at) {
		const auto [raw, distance] = queue[at];
		const auto value           = raw.Resolve();
		if (value.IsImmediate()) {
			found.emplace_back(value, distance);
			continue;
		}
		const auto* inst = value.TryInstruction();
		if (inst == nullptr || !seen.Insert(inst)) continue;
		switch (inst->GetOpcode()) {
			case ValueOpcode::Phi:
				for (size_t index = 0; index < inst->NumArgs(); ++index) queue.emplace_back(inst->Arg(index), distance + 1);
				break;
			case ValueOpcode::SelectU32:
				if (const auto pick = ev.Decide(inst->Arg(0))) {
					queue.emplace_back(inst->Arg(*pick ? 1 : 2), distance + 1);
				} else {
					queue.emplace_back(inst->Arg(1), distance + 1);
					queue.emplace_back(inst->Arg(2), distance + 1);
				}
				break;
			case ValueOpcode::ReadFirstLane:
			case ValueOpcode::ReadLane: queue.emplace_back(inst->Arg(0), distance + 1); break;
			case ValueOpcode::WriteLane:
				queue.emplace_back(inst->Arg(0), distance + 1);
				queue.emplace_back(inst->Arg(1), distance + 1);
				break;
			case ValueOpcode::LoadAddressU32:
			case ValueOpcode::ReadConstBuffer: found.emplace_back(value, distance); break;
			default:
				if (Evaluator::BufferWordRead(value) != nullptr) found.emplace_back(value, distance);
				break;
		}
	}
	return found;
}

struct Fields {
	std::vector<uint32_t>   indexed_keys;
	uint32_t                inline_key    = None;
	uint64_t                inline_offset = 0;

	std::optional<uint32_t> Dword(Store& store, uint32_t address) const {
		address = RecordAddress(store, address);
		const auto key    = store.Strip(address);
		const auto offset = store.F(address).constant;
		if (std::ranges::find(indexed_keys, key) != indexed_keys.end() && offset % 4u == 0 && offset < 256u) {
			return static_cast<uint32_t>(offset / 4u);
		}
		if (key == inline_key && offset >= inline_offset && (offset - inline_offset) % 4u == 0 && offset - inline_offset < 256u) {
			return static_cast<uint32_t>((offset - inline_offset) / 4u);
		}
		return std::nullopt;
	}

	std::optional<uint32_t> LoadDword(Store& store, uint32_t form) const {
		const auto atom = store.AtomOf(form);
		if (!atom) return std::nullopt;
		const auto& a = store.A(*atom);
		if (a.kind != Kind::Load || a.args[1] != 4) return std::nullopt;
		return Dword(store, static_cast<uint32_t>(a.args[0]));
	}
};

struct MaskField {
	uint32_t dword    = 0;
	uint32_t shift    = 0;
	uint32_t width    = 0;
	bool     variable = false;
	bool operator==(const MaskField&) const = default;
};

std::optional<MaskField> MaskOf(Store& store, const Fields& fields, uint32_t form, bool equal_one) {
	const auto* both = store.OpOf(form, static_cast<uint64_t>(ValueOpcode::BitwiseAnd32));
	const auto* bit  = store.OpOf(form, static_cast<uint64_t>(ValueOpcode::BitFieldUExtract));
	if (bit != nullptr && bit->args.size() == 4 && bit->args[3] == (Literal | 1u) && (bit->args[2] & Literal) != 0 && !(bit->args[1] & Literal)) {
		const auto dword = fields.LoadDword(store, static_cast<uint32_t>(bit->args[1]));
		const auto shift = static_cast<uint32_t>(bit->args[2] & 31u);
		if (dword) return MaskField {*dword, shift, 1};
	}
	if (both == nullptr || both->args.size() != 3 || equal_one) return std::nullopt;
	for (uint32_t side = 1; side <= 2; ++side) {
		const auto x = both->args[side], y = both->args[3 - side];
		if ((x & Literal) != 0) continue;
		const auto* shifted = store.OpOf(static_cast<uint32_t>(x), static_cast<uint64_t>(ValueOpcode::ShiftRightLogical32));
		const auto* field   = store.OpOf(static_cast<uint32_t>(x), static_cast<uint64_t>(ValueOpcode::BitFieldUExtract));
		std::optional<uint32_t> dword;
		uint32_t                shift = 0;
		if (shifted != nullptr && shifted->args.size() == 3 && (shifted->args[2] & Literal) != 0 && !(shifted->args[1] & Literal)) {
			dword = fields.LoadDword(store, static_cast<uint32_t>(shifted->args[1]));
			shift = static_cast<uint32_t>(shifted->args[2] & 31u);
		} else if (field != nullptr && field->args.size() == 4 && field->args[3] == (Literal | 8u) && (field->args[2] & Literal) != 0 &&
		           !(field->args[1] & Literal)) {
			dword = fields.LoadDword(store, static_cast<uint32_t>(field->args[1]));
			shift = static_cast<uint32_t>(field->args[2] & 31u);
		}
		if (dword && (y & Literal) == 0 && !fields.LoadDword(store, static_cast<uint32_t>(y)) && !store.ConstantOf(static_cast<uint32_t>(y))) {
			return MaskField {*dword, shift, 0, true};
		}
		if ((y & Literal) != 0 && (x & Literal) == 0) {
			const auto bits = static_cast<uint32_t>(y & 0xffffffffu);
			const auto at   = fields.LoadDword(store, static_cast<uint32_t>(x));
			if (!at || bits == 0) continue;
			const auto low  = static_cast<uint32_t>(std::countr_zero(bits));
			const auto mask = bits >> low;
			if ((mask & (mask + 1u)) != 0) continue;
			return MaskField {*at, low, static_cast<uint32_t>(std::popcount(mask))};
		}
	}
	return std::nullopt;
}

using Known = std::vector<std::pair<Value, bool>>;

std::optional<bool> Lookup(const Known& known, Value value) {
	value = value.Resolve();
	if (value.IsImmediate()) return value.GetType() == Type::U1 ? std::optional(value.U1()) : std::nullopt;
	for (const auto& [fact, holds]: known) {
		if (fact == value) return holds;
	}
	return std::nullopt;
}

bool Learn(Known& known, Value value, bool holds) {
	value = value.Resolve();
	if (value.IsEmpty()) return true;
	if (const auto already = Lookup(known, value)) return *already == holds;
	if (known.size() > 512) return true;
	known.emplace_back(value, holds);
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return true;
	switch (inst->GetOpcode()) {
		case ValueOpcode::ConditionRef: return Learn(known, inst->Arg(0), holds);
		case ValueOpcode::LogicalNot: return Learn(known, inst->Arg(0), !holds);
		case ValueOpcode::LogicalAnd:
		case ValueOpcode::LogicalOr:
			if (holds == (inst->GetOpcode() == ValueOpcode::LogicalAnd)) {
				const bool first = Learn(known, inst->Arg(0), holds);
				return Learn(known, inst->Arg(1), holds) && first;
			}
			return true;
		default: return true;
	}
}

bool Close(Known& known) {
	bool consistent = true;
	for (bool changed = true; changed && consistent;) {
		changed          = false;
		const auto count = known.size();
		for (size_t at = 0; at < count; ++at) {
			const auto [value, holds] = known[at];
			const auto* inst          = value.TryInstruction();
			if (inst == nullptr) continue;
			const auto op = inst->GetOpcode();
			if (!((op == ValueOpcode::LogicalAnd && !holds) || (op == ValueOpcode::LogicalOr && holds))) continue;
			const bool unit = op == ValueOpcode::LogicalAnd;
			for (uint32_t side = 0; side < 2; ++side) {
				const auto other = Lookup(known, inst->Arg(1 - side));
				if (Lookup(known, inst->Arg(side)) == unit && other != !unit) {
					consistent = consistent && !other && Learn(known, inst->Arg(1 - side), !unit);
					changed    = true;
				}
			}
		}
	}
	return consistent;
}

Known Executes(const Inst& load) {
	Known known;
	if (load.NumArgs() > 3) Learn(known, load.Arg(3), true);
	const Block* to = load.Parent();
	for (uint32_t depth = 0; depth < 8 && to != nullptr; ++depth) {
		const auto preds = to->ImmPredecessors();
		if (preds.size() != 1) break;
		const auto* from = preds[0];
		if (from->terminator.kind == CFG::TerminatorKind::ConditionalBranch && from->terminator.true_block != from->terminator.false_block) {
			Learn(known, from->condition, to == from->terminator.true_block);
		}
		to = from;
	}
	Close(known);
	return known;
}

SmallPtrSet<const Inst*, 16> Feeding(const Order& order, std::span<const Value> starts) {
	SmallPtrSet<const Inst*, 16> carried, seen;
	std::vector<Value>           pending(starts.begin(), starts.end());
	while (!pending.empty() && seen.Size() < 4096) {
		const auto* inst = pending.back().Resolve().TryInstruction();
		pending.pop_back();
		if (inst == nullptr || !seen.Insert(inst)) continue;
		if (inst->GetOpcode() == ValueOpcode::Phi && order.Carried(*inst)) {
			carried.Insert(inst);
			continue;
		}
		if (inst->GetOpcode() == ValueOpcode::LoadAddressU32 || inst->GetOpcode() == ValueOpcode::ReadConstBuffer) continue;
		for (size_t index = 0; index < inst->NumArgs(); ++index) pending.push_back(inst->Arg(index));
	}
	return carried;
}

std::optional<bool> Commits(const Order& order, const SmallPtrSet<const Inst*, 16>& bases, const Inst& load, Value test, bool want) {
	struct Step {
		const Inst* inst = nullptr;
		Known       known;
		uint32_t    depth = 0;
	};
	std::vector<Step> pending {{&load, Executes(load), 0}};
	bool              reached = false;
	for (size_t visited = 0; !pending.empty() && visited < 2048; ++visited) {
		auto step = std::move(pending.back());
		pending.pop_back();
		for (const auto& use: step.inst->Uses()) {
			const auto* user = use.user;
			const auto  op   = user->GetOpcode();
			if (op == ValueOpcode::MakeImageAddress || op == ValueOpcode::CompositeConstructU32x4 || bases.Contains(user)) {
				reached = true;
				if (Lookup(step.known, test) != want) return false;
				continue;
			}
			if (step.depth >= 24 || user->GetType() == Type::U1 || user->GetType() == Type::Void || op == ValueOpcode::LoadAddressU32 ||
			    op == ValueOpcode::ReadConstBuffer || op == ValueOpcode::GetAddressResource) {
				continue;
			}
			Step next {user, step.known, step.depth + 1};
			if (op == ValueOpcode::Phi && order.Carried(*user)) next.known.clear();
			if (op == ValueOpcode::SelectU32 || op == ValueOpcode::SelectF32) {
				if (use.operand == 0) continue;
				if (!Learn(next.known, user->Arg(0), use.operand == 1) || !Close(next.known)) continue;
			}
			pending.push_back(std::move(next));
		}
	}
	return reached ? std::optional(true) : std::nullopt;
}

bool Reach(const Program& program, const Order& order, Block* header, std::vector<std::pair<uint32_t, uint32_t>>& reach, Block*& latch) {
	if (header == nullptr || header->terminator.continue_block == nullptr || header->terminator.merge_block == nullptr) return false;
	latch              = header->terminator.continue_block;
	const auto entries = header->ImmPredecessors();
	if (entries.size() != 2 || std::ranges::find(entries, latch) == entries.end()) return false;
	uint32_t begin = UINT32_MAX;
	uint32_t last  = 0;
	for (auto at = order.Of(header); at <= order.Of(latch) && at < program.blocks.size(); ++at) {
		const auto* block = program.blocks[at];
		if (block->end_pc > block->start_pc) {
			begin = std::min(begin, block->start_pc);
			last  = std::max(last, block->end_pc);
		}
	}
	const auto* merge = header->terminator.merge_block;
	const auto  end   = merge->end_pc > merge->start_pc ? merge->start_pc : last;
	if (begin == UINT32_MAX || end <= begin) return false;
	reach.emplace_back(begin, end);
	return true;
}


OracleWalks Refuse(const char* reason, uint32_t detail = 0) {
	OracleWalks walks;
	walks.refusal = reason;
	walks.detail  = detail;
	return walks;
}

}

OracleWalks DeriveOracleWalks(const Program& program, std::span<Inst* const> intersections) {
	if (intersections.empty()) return Refuse("no intersection");
	const Order       order(program);
	const EdgeReach   edges(program, order);
	Store             store;
	std::vector<Site> sites;
	for (auto* bvh: intersections) {
		Site site {.bvh = bvh};
		site.descriptor = ProducerOf(bvh->Arg(0), ValueOpcode::CompositeConstructU32x4);
		site.address    = ProducerOf(bvh->Arg(1), ValueOpcode::MakeImageAddress);
		site.words      = (bvh->Flags<uint32_t>() & 0xffu) == 2u ? 2u : 1u;
		if (site.descriptor == nullptr || site.address == nullptr) return Refuse("an intersection has no composed descriptor");
		sites.push_back(std::move(site));
	}
	std::vector<std::tuple<Source, uint32_t, uint32_t>> named_sources;
	for (auto& site: sites) {
		Evaluator   ev(program, order, store, site.bvh->Arg(2));
		ev.Toward(edges, site.bvh->Parent());
		const auto* low   = ProducerOf(site.descriptor->Arg(0), ValueOpcode::CompositeExtractU64);
		const auto* field = low != nullptr ? ProducerOf(low->Arg(0), ValueOpcode::BitwiseAnd64) : nullptr;
		const auto* shift = field != nullptr ? ProducerOf(field->Arg(0), ValueOpcode::ShiftRightLogical64) : nullptr;
		site.nodes.push_back(site.address->Arg(0));
		if (shift != nullptr && ImmediateU32(shift->Arg(1)) == 8u && ImmediateU32(low->Arg(1)) == 0u) {
			site.bases = ev.Expanded(shift->Arg(0));
		} else if (ImmediateU32(site.descriptor->Arg(0)) == 0u && ImmediateU32(site.descriptor->Arg(1)) == 0x80000000u &&
		           site.words == 2u) {
			site.nodes.clear();
			for (const auto node: ev.Pair(site.address->Arg(0), site.address->Arg(1))) {
				const auto terms = store.F(node).terms;
				for (const auto& [atom, scale]: terms) {
					const auto a = store.A(atom);
					if (scale != 1) continue;
					if (a.width == 32 && a.kind == Kind::Opaque && a.inst != nullptr) {
						const auto value = Value(const_cast<Inst*>(a.inst));
						if (std::ranges::find(site.nodes, value) == site.nodes.end()) site.nodes.push_back(value);
					} else if (a.width == 64) {
						Append(site.bases, ev.Bases(store.Of(atom, 64)));
					}
				}
			}
		}
		for (const auto base: site.bases) {
			if (const auto named = NamedSourceOf(store, base)) {
				const auto at = std::ranges::find_if(named_sources, [&](const auto& entry) { return std::get<0>(entry) == *named; });
				if (at == named_sources.end()) {
					named_sources.emplace_back(*named, base, 1u);
				} else {
					++std::get<2>(*at);
				}
				site.top = true;
				continue;
			}
			if (const auto blas = BlasOf(store, base)) {
				for (const auto address: ev.Unroll(blas->address)) {
					site.blases.push_back({address, blas->packed});
				}
			}
		}
	}
	FlatU32Map<Source, 8> computed;
	for (auto& site: sites) {
		if (site.top) continue;
		Evaluator ev(program, order, store, site.bvh->Arg(2));
		ev.Toward(edges, site.bvh->Parent());
		for (const auto base: site.bases) {
			const auto blas = BlasOf(store, base);
			if (!blas) continue;
			const auto unrolled = ev.Unroll(blas->address);
			const bool record   = std::ranges::any_of(named_sources, [&](const auto& named) {
				return std::ranges::any_of(unrolled, [&](uint32_t address) { return RecordOf(store, address, std::get<1>(named)).has_value(); });
			});
			if (record) continue;
			auto source = ProgramSourceOf(store, base);
			if (!source) continue;
			std::erase_if(site.blases, [&](const Blas& entry) { return std::ranges::find(unrolled, entry.address) != unrolled.end(); });
			const auto at = std::ranges::find_if(named_sources, [&](const auto& entry) { return std::get<0>(entry) == *source; });
			if (at == named_sources.end()) {
				named_sources.emplace_back(*source, base, 1u);
			} else {
				++std::get<2>(*at);
			}
			computed.TryEmplace(base, std::move(*source));
			site.top = true;
		}
	}
	const auto source_of = [&](uint32_t base) -> std::optional<Source> {
		if (auto named = NamedSourceOf(store, base)) return named;
		const auto* at = computed.Find(base);
		return at == nullptr ? std::nullopt : std::optional<Source> {*at};
	};
	if (named_sources.empty()) return Refuse("no intersection reads a structure named by the user data");
	std::ranges::stable_sort(named_sources, [](const auto& a, const auto& b) {
		const auto a_named = std::get<0>(a).program.empty(), b_named = std::get<0>(b).program.empty();
		return a_named != b_named ? a_named : std::get<2>(a) > std::get<2>(b);
	});
	if (!std::get<0>(named_sources.front()).program.empty()) return Refuse("only computed headers name a structure");
	const auto header = std::get<1>(named_sources.front());
	std::optional<Record> indexed;
	std::vector<uint32_t> keys;
	std::vector<std::pair<uint32_t, uint64_t>> inlined;
	std::optional<bool>   packed;
	std::vector<bool> accepted(named_sources.size(), false);
	for (size_t named = 0; named < named_sources.size(); ++named) {
		auto                                        own_indexed = indexed;
		auto                                        own_packed  = packed;
		std::vector<uint32_t>                       own_keys;
		std::vector<std::pair<uint32_t, uint64_t>> own_inlined;
		const char*                                 conflict = nullptr;
		for (const auto& site: sites) {
			for (const auto& blas: site.blases) {
				const auto record = RecordOf(store, blas.address, std::get<1>(named_sources[named]));
				if (!record) continue;
				if (own_packed && *own_packed != blas.packed) conflict = "the BLAS address is read two ways";
				own_packed = blas.packed;
				if (record->indexed) {
					if (own_indexed && (own_indexed->base != record->base || own_indexed->stride != record->stride ||
					                    own_indexed->offset != record->offset)) {
						conflict = "several instance record arrays";
					}
					if (!own_indexed) own_indexed = record;
					own_keys.push_back(record->key);
				} else {
					own_inlined.emplace_back(record->key, record->offset);
				}
			}
		}
		if (conflict != nullptr) {
			if (named == 0) return Refuse(conflict);
			continue;
		}
		accepted[named] = true;
		indexed         = own_indexed;
		packed          = own_packed;
		keys.insert(keys.end(), own_keys.begin(), own_keys.end());
		inlined.insert(inlined.end(), own_inlined.begin(), own_inlined.end());
	}
	const auto record_of = [&](uint32_t address) {
		for (size_t named = 0; named < named_sources.size(); ++named) {
			if (!accepted[named]) continue;
			if (auto record = RecordOf(store, address, std::get<1>(named_sources[named]))) return record;
		}
		return std::optional<Record> {};
	};
	const auto tied = [&](const Form& form, uint32_t named) {
		const auto top  = store.F(named);
		auto       rest = form.terms;
		for (const auto& term: top.terms) {
			const auto at = std::ranges::find(rest, term);
			if (at == rest.end()) return false;
			rest.erase(at);
		}
		if (top.terms.empty() || form.constant < top.constant || form.constant - top.constant > 0xffffu) return false;
		if (rest.empty()) return true;
		if (rest.size() != 1 || rest[0].second != 1) return false;
		const auto& offset = store.A(rest[0].first);
		if (offset.kind != Kind::Load || offset.args[1] != 8) return false;
		const auto address = RecordAddress(store, static_cast<uint32_t>(offset.args[0]));
		return store.Strip(address) == named && indexed && store.F(address).constant == top.constant + indexed->base;
	};
	const auto bounded = [&](uint32_t base) {
		auto form = store.F(base);
		if (std::ranges::any_of(named_sources, [&](const auto& named) { return tied(form, std::get<1>(named)); })) return true;
		if (form.constant > 0xffffu) return false;
		form.constant = 0;
		return BlasOf(store, store.Make(form)).has_value();
	};
	if (!std::ranges::all_of(store.UnboundedBases(), bounded)) return Refuse("a buffer descriptor's high word is not proven to leave the stride bits clear");
	if (!indexed) return Refuse("no intersection reads an instance record");
	if (indexed->offset % 4u != 0) return Refuse("the BLAS address is not a record dword");
	Fields fields {.indexed_keys = keys};
	RayTracingLayout layout;
	layout.valid           = true;
	layout.instance_offset = indexed->base;
	layout.record_stride   = indexed->stride;
	layout.blas_dword      = static_cast<uint32_t>(indexed->offset / 4u);
	layout.blas_packed     = packed.value_or(false);
	layout.inline_type     = NoField;
	if (!inlined.empty()) {
		fields.inline_key    = inlined.front().first;
		fields.inline_offset = inlined.front().second - indexed->offset;
	}
	World world {};
	const Site*          top = nullptr;
	for (const auto& site: sites) {
		if (site.top && (top == nullptr || (top->blases.size() > 0 && site.blases.empty()))) top = &site;
	}
	{
		Evaluator ev(program, order, store, top->bvh->Arg(2));
		ev.Toward(edges, top->bvh->Parent());
		for (uint32_t k = 0; k < 6; ++k) {
			const auto current = ev.Strip(top->address->Arg(top->words + 1 + k));
			world[k].push_back(current);
			std::vector<Value> leaves {current};
			for (size_t at = 0; at < leaves.size() && at < 16; ++at) {
				const auto* inst = leaves[at].Resolve().TryInstruction();
				if (inst == nullptr) continue;
				const auto op = inst->GetOpcode();
				std::vector<Value> next;
				if (op == ValueOpcode::SelectU32 || op == ValueOpcode::SelectF32) {
					next = {inst->Arg(1), inst->Arg(2)};
				} else if (op == ValueOpcode::BitCastF32U32 || op == ValueOpcode::BitCastU32F32 || op == ValueOpcode::FPNeg32 ||
				           op == ValueOpcode::ReadFirstLane) {
					next = {inst->Arg(0)};
				}
				for (auto value: next) {
					value = value.Resolve();
					if (value.IsImmediate() || std::ranges::find(world[k], value) != world[k].end()) continue;
					world[k].push_back(value);
					leaves.push_back(value);
				}
			}
			const auto* phi = current.TryInstruction();
			if (phi == nullptr || !order.Carried(*phi)) continue;
			for (size_t index = 0; index < phi->NumArgs(); ++index) {
				if (order.Of(phi->PhiBlock(index)) >= order.Of(phi->Parent())) continue;
				std::vector<Value> pending {phi->Arg(index)};
				for (size_t at = 0; at < pending.size() && at < 32; ++at) {
					const auto value = pending[at].Resolve();
					if (value.IsImmediate() || std::ranges::find(world[k], value) != world[k].end()) continue;
					world[k].push_back(value);
					const auto* inst = value.TryInstruction();
					const auto  op   = inst->GetOpcode();
					if (op == ValueOpcode::SelectU32 || op == ValueOpcode::SelectF32) {
						pending.push_back(inst->Arg(1));
						pending.push_back(inst->Arg(2));
					} else if (op == ValueOpcode::BitCastF32U32 || op == ValueOpcode::BitCastU32F32 || op == ValueOpcode::ReadFirstLane) {
						pending.push_back(inst->Arg(0));
					}
				}
			}
		}
	}
	std::optional<std::array<uint8_t, 12>> transform;
	std::vector<const Site*>               lower;
	for (const auto& site: sites) {
		if (site.blases.empty()) continue;
		lower.push_back(&site);
		Evaluator ev(program, order, store, site.bvh->Arg(2));
		ev.Toward(edges, site.bvh->Parent());
		std::array<std::vector<FForm>, 6> rays;
		for (uint32_t k = 0; k < 6; ++k) {
			const auto arg   = site.address->Arg(site.words + 1 + k);
			const auto inner = ev.Strip(arg);
			rays[k]          = ev.Float(arg, world);
			if (const auto* phi = inner.TryInstruction(); phi != nullptr && order.Carried(*phi)) {
				for (size_t index = 0; index < phi->NumArgs(); ++index) {
					for (const auto& other: ev.Float(phi->Arg(index), world)) rays[k].push_back(other);
				}
			}
		}
		std::array<uint8_t, 12> found {};
		bool                    complete = true;
		for (uint32_t row = 0; row < 3 && complete; ++row) {
			bool matched = false;
			for (const auto& origin: rays[row]) {
				if (matched) break;
				if (origin[3] != None || origin[4] != None || origin[5] != None || origin[0] == None || origin[1] == None ||
				    origin[2] == None || origin[6] == None) {
					continue;
				}
				std::array<std::optional<uint32_t>, 4> dwords;
				for (uint32_t c = 0; c < 3; ++c) dwords[c] = fields.LoadDword(store, origin[c]);
				dwords[3] = fields.LoadDword(store, origin[6]);
				if (!dwords[0] || !dwords[1] || !dwords[2] || !dwords[3]) continue;
				for (const auto& direction: rays[3 + row]) {
					if (direction[0] != None || direction[1] != None || direction[2] != None || direction[6] != None) continue;
					if (direction[3] != origin[0] || direction[4] != origin[1] || direction[5] != origin[2]) continue;
					for (uint32_t c = 0; c < 4; ++c) found[row * 4 + c] = static_cast<uint8_t>(*dwords[c]);
					matched = true;
					break;
				}
			}
			complete = matched;
		}
		if (!complete) continue;
		if (transform && *transform != found) return Refuse("two instance transforms");
		transform = found;
	}
	if (!transform) return Refuse("the instance transform is not affine in the ray");
	layout.transform = *transform;
	SmallU32Set<16> floats;
	{
		Evaluator ev(program, order, store, Value {});
		for (auto* block: program.blocks) {
			for (auto& inst: *block) {
				const auto op = inst.GetOpcode();
				if (op != ValueOpcode::LoadAddressU32 && op != ValueOpcode::ReadConstBuffer &&
				    Evaluator::BufferWordRead(Value(&inst)) == nullptr) {
					continue;
				}
				const bool number = std::ranges::any_of(inst.Uses(), [](const Use& use) {
					return use.user->GetOpcode() == ValueOpcode::BitCastF32U32;
				});
				if (!number) continue;
				for (const auto word: ev.Word(Value(&inst))) {
					if (const auto dword = fields.LoadDword(store, word)) floats.Insert(*dword);
				}
			}
		}
	}
	const auto excluded = [&](uint32_t dword) {
		return floats.Contains(dword) || std::ranges::find(layout.transform, static_cast<uint8_t>(dword)) != layout.transform.end() ||
		       dword == layout.blas_dword || dword == layout.blas_dword + 1u;
	};
	std::vector<std::pair<uint32_t, uint32_t>> roots;
	std::vector<uint32_t>                      inline_roots;
	for (const auto* site: lower) {
		Evaluator ev(program, order, store, site->bvh->Arg(2));
		ev.Toward(edges, site->bvh->Parent());
		for (const auto& [value, distance]: NodeSources(ev, site->nodes)) {
			if (value.IsImmediate()) continue;
			for (const auto word: ev.Word(value)) {
				const auto dword = fields.LoadDword(store, word);
				if (!dword || excluded(*dword)) continue;
				const auto at = std::ranges::find_if(roots, [&](const auto& root) { return root.first == *dword; });
				if (at == roots.end()) {
					roots.emplace_back(*dword, distance);
				} else {
					at->second = std::min(at->second, distance);
				}
				for (const auto& use: value.Resolve().TryInstruction()->Uses()) {
					const auto* user = use.user;
					Value       other;
					if (user->GetOpcode() == ValueOpcode::SelectU32 && use.operand != 0) other = user->Arg(3 - use.operand);
					if (user->GetOpcode() == ValueOpcode::Phi && user->NumArgs() == 2) other = user->Arg(1 - use.operand);
					const auto constant = ImmediateU32(other);
					if (constant && (*constant & 7u) >= 4u && (*constant & 7u) <= 5u &&
					    std::ranges::find(inline_roots, *constant) == inline_roots.end()) {
						inline_roots.push_back(*constant);
					}
				}
			}
		}
	}
	if (roots.empty()) return Refuse("no record dword reaches a node argument");
	std::ranges::stable_sort(roots, [](const auto& a, const auto& b) { return a.second < b.second; });
	std::vector<uint32_t> tops;
	{
		Evaluator ev(program, order, store, top->bvh->Arg(2));
		ev.Toward(edges, top->bvh->Parent());
		for (const auto& [value, distance]: NodeSources(ev, top->nodes)) {
			const auto constant = ImmediateU32(value);
			if (!constant || *constant == 0xffffffffu || (*constant & 7u) < 4u || (*constant & 7u) > 5u) continue;
			if (std::ranges::find(tops, *constant) == tops.end()) tops.push_back(*constant);
		}
	}
	if (tops.empty()) return Refuse("the top-level root is not a constant");
	if (!inlined.empty()) {
		std::optional<uint32_t> type;
		uint32_t                types = 0xffu;
		Evaluator               ev(program, order, store, Value {});
		const auto              start = store.Lo(store.Add(header, store.Constant(64, fields.inline_offset)));
		std::vector<uint32_t>   starts;
		for (const auto key: keys) starts.push_back(store.Lo(key));
		const auto in = [&](Value value, bool inline_record) {
			return std::ranges::any_of(ev.Word(value), [&](uint32_t word) {
				if (inline_record ? word == start : std::ranges::find(starts, word) != starts.end()) return true;
				const auto atom = store.AtomOf(word);
				if (!atom || store.A(*atom).kind != Kind::Load) return false;
				const auto key = store.Strip(RecordAddress(store, static_cast<uint32_t>(store.A(*atom).args[0])));
				return inline_record ? key == fields.inline_key : std::ranges::find(keys, key) != keys.end();
			});
		};
		const auto here = [&](Value value) { return in(value, true) && !in(value, false); };
		for (auto* block: program.blocks) {
			for (auto& inst: *block) {
				if (inst.GetOpcode() == ValueOpcode::Phi && !order.Carried(inst)) {
					bool other = false;
					for (size_t index = 0; index < inst.NumArgs(); ++index) other = other || in(inst.Arg(index), false);
					for (size_t index = 0; index < inst.NumArgs() && other; ++index) {
						if (!here(inst.Arg(index))) continue;
						const auto edge = EdgeTypes(inst.Parent(), inst.PhiBlock(index));
						if (edge && *edge != 0) types &= *edge;
					}
				} else if (inst.GetOpcode() == ValueOpcode::SelectU32) {
					for (uint32_t arm = 1; arm <= 2; ++arm) {
						if (!here(inst.Arg(arm)) || !in(inst.Arg(3 - arm), false)) continue;
						Assumed assumed;
						auto    inner = inst.Arg(arm).Resolve();
						for (uint32_t depth = 0; depth < 8; ++depth) {
							const auto* select = ProducerOf(inner, ValueOpcode::SelectU32);
							if (select == nullptr) break;
							const bool first = here(select->Arg(1)), second = here(select->Arg(2));
							if (first == second) break;
							assumed.emplace_back(select->Arg(0).Resolve(), first);
							inner = select->Arg(first ? 1 : 2).Resolve();
						}
						const auto edge = TypesWhere(inst.Arg(0), arm == 1, assumed);
						if (edge && *edge != 0) types &= *edge;
					}
				}
			}
		}
		if (std::popcount(types) == 1) type = static_cast<uint32_t>(std::countr_zero(types));
		if (!type || fields.inline_offset % 4u != 0 || fields.inline_offset >= 2048u) return Refuse("the inline record type is not found");
		layout.inline_type   = *type;
		layout.inline_offset = static_cast<uint32_t>(fields.inline_offset);
		layout.inline_root   = inline_roots.empty() ? tops.front() : inline_roots.front();
	}
	std::vector<bool> node_counts;
	{
		std::array<std::optional<bool>, 2> counts;
		for (const auto* site: {top, lower.front()}) {
			auto&      count = counts[site == top ? 0 : 1];
			Evaluator  ev(program, order, store, site->bvh->Arg(2));
			Value      size = site->descriptor->Arg(2);
			const auto* part = ProducerOf(size, ValueOpcode::CompositeExtractU64);
			if (part != nullptr && ImmediateU32(part->Arg(1)) == 0u) {
				const auto* masked = ProducerOf(part->Arg(0), ValueOpcode::BitwiseAnd64);
				const auto* wide   = masked != nullptr ? ProducerOf(masked->Arg(0), ValueOpcode::CompositeConstructU64) : nullptr;
				if (wide != nullptr) size = wide->Arg(0);
			}
			for (const auto word: ev.Word(size)) {
				const auto& form = store.F(word);
				if (form.terms.size() != 1 || form.terms[0].second != 1) continue;
				const auto& load = store.A(form.terms[0].first);
				if (load.kind != Kind::Load || load.args[1] != 4) continue;
				const auto at = store.F(static_cast<uint32_t>(load.args[0])).constant;
				if (site == top) {
					count = at == 80u && form.constant == 0xffffffffu;
					break;
				}
				if (at == 80u) count = true;
				if (at == 88u) count = false;
			}
			if (site != top && count && *count && layout.inline_type != NoField) count = false;
			if (site == top && lower.front() == top) break;
		}
		const auto first     = counts[0] ? counts[0] : counts[1];
		layout.node_count_80 = first.value_or(false);
		if (counts[0] && counts[1] && *counts[0] != *counts[1]) node_counts.push_back(*counts[1]);
	}
	std::vector<OracleImprovement> improvements;
	{
		std::vector<MaskField>                                masks;
		std::vector<std::tuple<MaskField, const Inst*, bool>> tests;
		Evaluator                                             ev(program, order, store, Value {});
		const auto test = [&](const MaskField& mask, const Inst& inst, bool nonzero) {
			if (mask.width == 0 || mask.width > 31u || excluded(mask.dword)) return;
			if (std::ranges::none_of(tests, [&](const auto& other) { return std::get<0>(other) == mask && std::get<1>(other) == &inst; })) {
				tests.emplace_back(mask, &inst, nonzero);
			}
		};
		for (auto* block: program.blocks) {
			for (auto& inst: *block) {
				const auto op = inst.GetOpcode();
				const bool left  = op == ValueOpcode::UGreaterThan32 || op == ValueOpcode::ULessThanEqual32;
				const bool right = op == ValueOpcode::ULessThan32 || op == ValueOpcode::UGreaterThanEqual32;
				if (left || right) {
					const auto below = ImmediateU32(inst.Arg(left ? 1 : 0));
					if (!below || *below == 0u || *below > 0xffffffu || (*below & (*below + 1u)) != 0) continue;
					for (const auto word: ev.Word(inst.Arg(left ? 0 : 1))) {
						const auto dword = fields.LoadDword(store, word);
						if (!dword) continue;
						const auto low = static_cast<uint32_t>(std::popcount(*below));
						test({*dword, low, 32u - low, false}, inst, op == ValueOpcode::UGreaterThan32 || op == ValueOpcode::ULessThan32);
					}
					continue;
				}
				if (op != ValueOpcode::INotEqual32 && op != ValueOpcode::IEqual32) continue;
				for (uint32_t side = 0; side < 2; ++side) {
					const auto constant = ImmediateU32(inst.Arg(side));
					if (!constant || (*constant != 0u && !(op == ValueOpcode::IEqual32 && *constant == 1u))) continue;
					if (op == ValueOpcode::IEqual32 && *constant == 0u) continue;
					for (const auto word: ev.Word(inst.Arg(1 - side))) {
						const auto mask = MaskOf(store, fields, word, op == ValueOpcode::IEqual32);
						if (!mask) continue;
						if (!mask->variable) {
							test(*mask, inst, true);
						} else if (!excluded(mask->dword) && std::ranges::find(masks, *mask) == masks.end()) {
							masks.push_back(*mask);
						}
					}
				}
			}
		}
		layout.mask_dword = NoField;
		layout.mask_shift = 0;
		layout.mask_width = 0;
		if (masks.size() == 1) {
			layout.mask_dword = masks.front().dword;
			layout.mask_shift = masks.front().shift;
		} else if (masks.empty() && !tests.empty()) {
			std::vector<Value> starts;
			for (const auto& site: sites) {
				starts.push_back(site.descriptor->Arg(0));
				starts.push_back(site.descriptor->Arg(1));
				starts.push_back(site.address->Arg(0));
				if (site.words == 2u) starts.push_back(site.address->Arg(1));
			}
			const auto               bases = Feeding(order, starts);
			std::vector<const Inst*> entries;
			for (auto* block: program.blocks) {
				for (auto& inst: *block) {
					if (inst.GetOpcode() != ValueOpcode::LoadAddressU32) continue;
					const bool blas = std::ranges::any_of(ev.Address(inst), [&](uint32_t address) {
						const auto record = record_of(address);
						return record && (record->indexed ? record->offset == indexed->offset && record->stride == indexed->stride
						                                  : record->key == fields.inline_key && !inlined.empty() && record->offset == inlined.front().second);
					});
					if (blas) entries.push_back(&inst);
				}
			}
			for (const auto& [mask, inst, nonzero]: tests) {
				size_t     committed = 0;
				const bool proven    = std::ranges::all_of(entries, [&](const Inst* load) {
					const auto commits = Commits(order, bases, *load, Value(const_cast<Inst*>(inst)), nonzero);
					committed += commits.has_value() ? 1u : 0u;
					return commits.value_or(true);
				}) && committed != 0;
				const OracleImprovement improvement {OracleImprovementMask, mask.dword, mask.shift, mask.width};
				if (proven && std::ranges::find(improvements, improvement) == improvements.end()) improvements.push_back(improvement);
			}
		}
	}
	OracleWalks walks;
	std::vector<std::pair<uint32_t, uint32_t>> reach;
	std::vector<uint32_t> listed(named_sources.size(), UINT32_MAX);
	for (size_t named = 0; named < named_sources.size(); ++named) {
		if (!accepted[named]) continue;
		const auto& source = std::get<0>(named_sources[named]);
		listed[named]      = static_cast<uint32_t>(walks.headers.size());
		walks.headers.push_back({source.user_sgpr, source.header_offset, source.header_vsharp, 0, {}, source.program});
	}
	for (const auto& site: sites) {
		if (!site.top) continue;
		Block* header_block = OutermostLoop(program, order, site.bvh->Parent());
		if (header_block == nullptr) return Refuse("a top-level intersection is not in a natural loop");
		const auto known = std::ranges::find_if(walks.loops, [&](const auto& loop) { return loop.first == header_block; });
		auto       at    = static_cast<size_t>(known - walks.loops.begin());
		if (known == walks.loops.end()) {
			Block* latch = nullptr;
			if (!Reach(program, order, header_block, reach, latch)) return Refuse("the walk has no code range");
			walks.loops.emplace_back(header_block, latch);
			walks.loop_headers.emplace_back();
			at = walks.loops.size() - 1;
		}
		for (const auto base: site.bases) {
			const auto named = source_of(base);
			if (!named) continue;
			const auto found = std::ranges::find_if(named_sources, [&](const auto& entry) { return std::get<0>(entry) == *named; });
			const auto index = listed[static_cast<size_t>(found - named_sources.begin())];
			auto&      list  = walks.loop_headers[at];
			if (index != UINT32_MAX && std::ranges::find(list, index) == list.end()) list.push_back(index);
		}
	}
	if (walks.loops.empty()) return Refuse("no intersection starts a top-level walk");
	node_counts.insert(node_counts.begin(), layout.node_count_80);
	std::vector<uint32_t> candidates;
	for (const auto& [root, distance]: roots) {
		if (layout.mask_dword == NoField || root != layout.mask_dword) candidates.push_back(root);
	}
	std::vector<std::array<size_t, 5>> picks;
	for (size_t source = 0; source < named_sources.size(); ++source) {
		if (!accepted[source] || !std::get<0>(named_sources[source]).program.empty()) continue;
		for (size_t count = 0; count < node_counts.size(); ++count) {
			for (size_t tlas_root = 0; tlas_root < tops.size(); ++tlas_root) {
				for (size_t root = 0; root < candidates.size() && picks.size() < 4096; ++root) {
					const auto shifts = static_cast<size_t>(source != 0) + (count != 0) + (tlas_root != 0) + (root != 0);
					picks.push_back({shifts, source, count, tlas_root, root});
				}
			}
		}
	}
	std::ranges::stable_sort(picks, [](const auto& a, const auto& b) { return a[0] < b[0]; });
	for (const auto& pick: picks) {
		if (walks.sources.size() >= MaxHypotheses) break;
		const auto& source       = std::get<0>(named_sources[pick[1]]);
		auto        hypothesis   = layout;
		hypothesis.root_dword    = candidates[pick[4]];
		hypothesis.node_count_80 = node_counts[pick[2]];
		NativeTraversals traversals;
		traversals.source_valid  = true;
		traversals.user_sgpr     = source.user_sgpr;
		traversals.header_offset = source.header_offset;
		traversals.header_vsharp = source.header_vsharp;
		traversals.root          = tops[pick[3]];
		traversals.layout        = hypothesis.Pack();
		traversals.reach         = reach;
		walks.sources.push_back(std::move(traversals));
	}
	walks.improvements = std::move(improvements);
	if (walks.sources.empty()) return Refuse("no record dword reaches a node argument");
	return walks;
}

}
