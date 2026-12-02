#ifndef KYTY_COMMON_UNIQUEFUNCTION_H_
#define KYTY_COMMON_UNIQUEFUNCTION_H_

#include <cstddef>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace Common {

template <typename Result, typename... Args>
class UniqueFunction {
public:
	UniqueFunction() noexcept = default;

	template <typename Function, typename Callable = std::decay_t<Function>,
	          typename = std::enable_if_t<!std::is_same_v<Callable, UniqueFunction>>>
	UniqueFunction(Function&& function) {
		if constexpr (Fits<Callable>) {
			::new (static_cast<void*>(m_storage)) Callable(std::forward<Function>(function));
			m_invoke = [](void* storage, Args&&... args) -> Result {
				return (*std::launder(static_cast<Callable*>(storage)))(
				    std::forward<Args>(args)...);
			};
			m_manage = [](void* target, void* source) {
				auto* callable = std::launder(static_cast<Callable*>(source));
				if (target != nullptr) {
					::new (target) Callable(std::move(*callable));
				}
				callable->~Callable();
			};
		} else {
			auto* callable = new Callable(std::forward<Function>(function));
			::new (static_cast<void*>(m_storage)) Callable*(callable);
			m_invoke = [](void* storage, Args&&... args) -> Result {
				return (**std::launder(static_cast<Callable**>(storage)))(
				    std::forward<Args>(args)...);
			};
			m_manage = [](void* target, void* source) {
				auto* pointer = *std::launder(static_cast<Callable**>(source));
				if (target != nullptr) {
					::new (target) Callable*(pointer);
				} else {
					delete pointer;
				}
			};
		}
	}

	UniqueFunction(UniqueFunction&& other) noexcept { MoveFrom(other); }

	UniqueFunction& operator=(UniqueFunction&& other) noexcept {
		if (this != &other) {
			Reset();
			MoveFrom(other);
		}
		return *this;
	}

	UniqueFunction(const UniqueFunction&)            = delete;
	UniqueFunction& operator=(const UniqueFunction&) = delete;
	~UniqueFunction() { Reset(); }

	Result operator()(Args... args) const { return m_invoke(m_storage, std::forward<Args>(args)...); }

	explicit operator bool() const noexcept { return m_invoke != nullptr; }

	void Reset() noexcept {
		if (m_manage != nullptr) {
			m_manage(nullptr, m_storage);
		}
		m_invoke = nullptr;
		m_manage = nullptr;
	}

private:
	static constexpr size_t Capacity = 64;

	template <typename Callable>
	static constexpr bool Fits = sizeof(Callable) <= Capacity &&
	                             alignof(Callable) <= alignof(std::max_align_t) &&
	                             std::is_nothrow_move_constructible_v<Callable>;

	void MoveFrom(UniqueFunction& other) noexcept {
		if (other.m_manage != nullptr) {
			other.m_manage(m_storage, other.m_storage);
		}
		m_invoke       = other.m_invoke;
		m_manage       = other.m_manage;
		other.m_invoke = nullptr;
		other.m_manage = nullptr;
	}

	alignas(std::max_align_t) mutable std::byte m_storage[Capacity];
	Result (*m_invoke)(void* storage, Args&&... args) = nullptr;
	void (*m_manage)(void* target, void* source)      = nullptr;
};

}

#endif
