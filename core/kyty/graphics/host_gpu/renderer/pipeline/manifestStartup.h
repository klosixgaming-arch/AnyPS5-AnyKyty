#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

inline std::vector<std::filesystem::path> FindManifestFiles(std::span<const std::filesystem::path> folders,
                                                            const std::string& title, const std::string& stem) {
	std::vector<std::filesystem::path> files;
	if (folders.empty()) return files;

	const auto append = [&](const std::filesystem::path& path) {
		std::error_code error;
		if (std::filesystem::is_regular_file(path, error) && std::ranges::find(files, path) == files.end()) {
			files.push_back(path);
		}
	};
	for (const auto& folder: folders) {
		append(folder / (stem + ".kpm"));
	}
	if (files.empty()) {
		const auto prefix = std::filesystem::path(title + "_");
		for (const auto& folder: folders) {
			std::error_code error;
			for (const auto& entry: std::filesystem::directory_iterator(folder, error)) {
				const auto path = entry.path();
				if (path.filename().native().starts_with(prefix.native()) && path.extension() == ".kpm") {
					append(path);
				}
			}
		}
	}
	append(folders.back() / (stem + ".shared.kpm"));
	for (const auto& folder: folders) {
		append(folder / (stem + ".compute.kpm"));
		append(folder / (stem + ".graphics.kpm"));
	}
	return files;
}

inline auto NextManifestModule(std::deque<uint32_t>& jobs, std::span<const uint32_t> ranks,
                               std::span<const std::size_t> guest_words, bool allow_large, bool prefer_large) {
	constexpr std::size_t SmallGuestWords = 2048;
	const auto small = [&](uint32_t job) { return guest_words[job] <= SmallGuestWords; };
	if (!allow_large) return std::ranges::find_if(jobs, small);
	if (prefer_large && !jobs.empty()) {
		const auto rank = [&](uint32_t job) { return ranks[job]; };
		const auto last = std::prev(std::ranges::upper_bound(jobs, rank(jobs.front()), {}, rank));
		if (!small(*last)) return last;
	}
	return jobs.begin();
}

inline constexpr uint8_t ManifestPipelineFailed  = UINT8_MAX;
inline constexpr uint8_t ManifestPipelineSkipped = UINT8_MAX - 1;

enum class ManifestStage { Pending, Built, Failed, Refused };

struct ManifestPipelineChange {
	bool queue   = false;
	int  skipped = 0;
};

inline constexpr uint32_t ManifestNoStage = UINT32_MAX;

inline std::vector<std::array<uint32_t, 4>> GenericStageProjections(const std::array<uint32_t, 4>& stages,
                                                                    std::span<const uint32_t>      exact,
                                                                    std::span<const uint32_t>      generic) {
	std::vector<std::array<uint32_t, 4>> projections;
	std::array<uint32_t, 4>              own = stages;
	uint32_t                             present = 0;
	uint32_t                             capable = 0;
	for (std::size_t slot = 0; slot < stages.size(); ++slot) {
		if (stages[slot] == ManifestNoStage) continue;
		if (stages[slot] >= exact.size()) return projections;
		own[slot] = exact[stages[slot]];
		present |= 1u << slot;
		if (stages[slot] < generic.size() && generic[stages[slot]] != ManifestNoStage) capable |= 1u << slot;
	}
	const bool pair = std::popcount(present) <= 2;
	if (capable == 0u || (!pair && capable != present)) return projections;
	for (uint32_t subset = capable; subset != 0u; subset = (subset - 1u) & capable) {
		if (!pair && subset != present) continue;
		auto candidate = own;
		for (std::size_t slot = 0; slot < stages.size(); ++slot) {
			if ((subset & (1u << slot)) != 0u) candidate[slot] = generic[stages[slot]];
		}
		if (candidate != own && std::ranges::find(projections, candidate) == projections.end()) {
			projections.push_back(candidate);
		}
	}
	return projections;
}

inline void AddManifestStage(uint8_t& missing, ManifestStage stage) {
	if (stage == ManifestStage::Failed) {
		missing = ManifestPipelineFailed;
	} else if (stage == ManifestStage::Refused) {
		if (missing != ManifestPipelineFailed) missing = ManifestPipelineSkipped;
	} else if (stage == ManifestStage::Pending && missing != ManifestPipelineFailed &&
	           missing != ManifestPipelineSkipped) {
		++missing;
	}
}

inline ManifestPipelineChange FinishManifestPipelineStages(uint8_t missing) {
	if (missing == ManifestPipelineSkipped) return {.skipped = 1};
	return {.queue = missing == 0};
}

inline ManifestPipelineChange SettleManifestStage(uint8_t& missing, ManifestStage stage) {
	switch (stage) {
		case ManifestStage::Pending: return {};
		case ManifestStage::Built:
			if (missing == ManifestPipelineFailed || missing == ManifestPipelineSkipped || missing == 0) return {};
			return {.queue = --missing == 0};
		case ManifestStage::Failed: {
			const int skipped = missing == ManifestPipelineSkipped ? -1 : 0;
			missing           = ManifestPipelineFailed;
			return {.skipped = skipped};
		}
		case ManifestStage::Refused:
			if (missing == ManifestPipelineFailed || missing == ManifestPipelineSkipped) return {};
			missing = ManifestPipelineSkipped;
			return {.skipped = 1};
	}
	return {};
}

[[nodiscard]] inline bool ManifestPipelineUnresolved(uint8_t missing) {
	return missing != 0 && missing != ManifestPipelineSkipped;
}

enum class ManifestWant { Unknown, Held, Promoted };

template <class Key, class Hash = std::hash<Key>>
class ManifestPromotion {
public:
	void Begin(const Key& key) {
		End(key);
		m_held.emplace(key, Entry {});
	}

	void Compile(const Key& key) {
		if (const auto found = m_held.find(key); found != m_held.end()) found->second.compiling = true;
	}

	ManifestWant Ask(const Key& key) {
		const auto found = m_held.find(key);
		if (found == m_held.end()) return ManifestWant::Unknown;
		if (std::exchange(found->second.wanted, true)) return ManifestWant::Held;
		++m_wanted;
		return ManifestWant::Promoted;
	}

	[[nodiscard]] bool Wanted(const Key& key) const {
		const auto found = m_held.find(key);
		return found != m_held.end() && found->second.wanted;
	}

	[[nodiscard]] bool Holds(const Key& key) const { return m_held.contains(key); }

	[[nodiscard]] bool Compiling(const Key& key) const {
		const auto found = m_held.find(key);
		return found != m_held.end() && found->second.compiling;
	}

	void End(const Key& key) {
		const auto found = m_held.find(key);
		if (found == m_held.end()) return;
		if (found->second.wanted) --m_wanted;
		m_held.erase(found);
	}

	[[nodiscard]] std::size_t Held() const { return m_held.size(); }
	[[nodiscard]] std::size_t WantedCount() const { return m_wanted; }

private:
	struct Entry {
		bool wanted    = false;
		bool compiling = false;
	};
	std::unordered_map<Key, Entry, Hash> m_held;
	std::size_t                          m_wanted = 0;
};

template <class Job>
class ManifestCompileQueue {
public:
	ManifestCompileQueue(uint32_t background, uint32_t promoted): m_background(background), m_promoted(promoted) {}

	void SetWorkers(uint32_t workers) { m_workers = std::max(1u, workers); }

	void Push(Job job) { m_jobs.push_back(std::move(job)); }

	template <class Wanted>
	[[nodiscard]] std::optional<size_t> NextWanted(bool any_wanted, Wanted&& wanted) const {
		if (any_wanted && m_running < BackgroundLimit() + m_promoted) {
			for (size_t i = 0; i < m_jobs.size(); ++i) {
				if (wanted(m_jobs[i])) return i;
			}
		}
		return std::nullopt;
	}

	[[nodiscard]] std::optional<size_t> NextBackground(bool uncapped = false) const {
		if (!m_jobs.empty() && (uncapped || m_running < BackgroundLimit())) return size_t {0};
		return std::nullopt;
	}

	template <class Wanted>
	[[nodiscard]] std::optional<size_t> Next(bool any_wanted, Wanted&& wanted) const {
		if (const auto promoted = NextWanted(any_wanted, std::forward<Wanted>(wanted))) return promoted;
		return NextBackground();
	}

	[[nodiscard]] std::optional<size_t> Front() const {
		return m_jobs.empty() ? std::nullopt : std::optional<size_t> {0};
	}

	Job Take(size_t index) {
		auto job = std::move(m_jobs[index]);
		m_jobs.erase(m_jobs.begin() + static_cast<std::ptrdiff_t>(index));
		++m_running;
		return job;
	}

	template <class Matches>
	[[nodiscard]] std::optional<Job> Steal(Matches&& matches) {
		for (size_t i = 0; i < m_jobs.size(); ++i) {
			if (matches(m_jobs[i])) {
				auto job = std::move(m_jobs[i]);
				m_jobs.erase(m_jobs.begin() + static_cast<std::ptrdiff_t>(i));
				return job;
			}
		}
		return std::nullopt;
	}

	void Done() {
		if (m_running != 0) --m_running;
	}

	[[nodiscard]] uint32_t BackgroundLimit() const {
		return std::max(1u, std::min(m_background, m_workers > 1 ? m_workers - 1 : 1u));
	}
	[[nodiscard]] bool     Empty() const { return m_jobs.empty(); }
	[[nodiscard]] size_t   Size() const { return m_jobs.size(); }
	[[nodiscard]] uint32_t Running() const { return m_running; }

private:
	std::deque<Job> m_jobs;
	uint32_t        m_background;
	uint32_t        m_promoted;
	uint32_t        m_workers = 1;
	uint32_t        m_running = 0;
};

struct ManifestStartupWait {
	using Clock = std::chrono::steady_clock;

	ManifestStartupWait(Clock::time_point now, std::chrono::seconds maximum)
	    : limit(now + maximum), last_progress(now) {}

	[[nodiscard]] Clock::time_point Deadline() const {
		return std::min(limit, last_progress + std::chrono::seconds(120));
	}

	[[nodiscard]] std::string_view ReleaseReason(Clock::time_point now) const {
		if (now >= limit) return "timed out";
		if (now >= Deadline()) return "stalled";
		return {};
	}

	Clock::time_point limit;
	Clock::time_point last_progress;
};

}
