#ifndef KYTY_COMMON_CACHETOPOLOGY_H_
#define KYTY_COMMON_CACHETOPOLOGY_H_

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace Common {

inline std::vector<int> ParseCpuList(std::string_view text) {
	std::vector<int> cpus;
	while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) {
		text.remove_suffix(1);
	}
	while (!text.empty()) {
		const auto comma = text.find(',');
		const auto range = text.substr(0, comma);
		const auto dash  = range.find('-');
		const std::string first(range.substr(0, dash));
		const std::string last(dash == std::string_view::npos ? range : range.substr(dash + 1));
		char*             end_first = nullptr;
		char*             end_last  = nullptr;
		const long        low       = std::strtol(first.c_str(), &end_first, 10);
		const long        high      = std::strtol(last.c_str(), &end_last, 10);
		if (first.empty() || last.empty() || *end_first != '\0' || *end_last != '\0' || low < 0 || high < low) {
			return {};
		}
		for (long cpu = low; cpu <= high; cpu++) {
			cpus.push_back(static_cast<int>(cpu));
		}
		if (comma == std::string_view::npos) {
			break;
		}
		text.remove_prefix(comma + 1);
	}
	return cpus;
}

inline uint64_t ParseCacheSize(std::string_view text) {
	while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) {
		text.remove_suffix(1);
	}
	const std::string value(text);
	char*             end  = nullptr;
	const auto        size = std::strtoull(value.c_str(), &end, 10);
	if (end == value.c_str()) {
		return 0;
	}
	switch (*end) {
		case '\0': return size;
		case 'K': return size << 10u;
		case 'M': return size << 20u;
		case 'G': return size << 30u;
		default: return 0;
	}
}

inline std::vector<int> LargestCacheCpus(const std::filesystem::path& cpu_root) {
	struct Group {
		uint64_t         size = 0;
		std::vector<int> cpus;
	};
	const auto read = [](const std::filesystem::path& path) {
		std::ifstream file(path);
		std::string   text;
		std::getline(file, text);
		return text;
	};
	std::vector<Group> groups;
	std::error_code    error;
	for (const auto& entry: std::filesystem::directory_iterator(cpu_root, error)) {
		const auto name = entry.path().filename().string();
		if (name.size() < 4 || name.compare(0, 3, "cpu") != 0 ||
		    !std::all_of(name.begin() + 3, name.end(), [](char c) { return c >= '0' && c <= '9'; })) {
			continue;
		}
		int                   best_level = 0;
		std::filesystem::path best;
		for (int index = 0; index < 16; index++) {
			const auto dir = entry.path() / "cache" / ("index" + std::to_string(index));
			if (!std::filesystem::exists(dir / "level", error)) {
				continue;
			}
			const int level = std::atoi(read(dir / "level").c_str());
			if (level > best_level) {
				best_level = level;
				best       = dir;
			}
		}
		if (best_level == 0) {
			continue;
		}
		Group group {ParseCacheSize(read(best / "size")), ParseCpuList(read(best / "shared_cpu_list"))};
		if (group.size == 0 || group.cpus.empty()) {
			continue;
		}
		if (std::none_of(groups.begin(), groups.end(), [&](const Group& other) { return other.cpus == group.cpus; })) {
			groups.push_back(std::move(group));
		}
	}
	const Group* chosen = nullptr;
	for (const auto& group: groups) {
		if (chosen == nullptr || group.size > chosen->size ||
		    (group.size == chosen->size && group.cpus.front() < chosen->cpus.front())) {
			chosen = &group;
		}
	}
	return chosen == nullptr ? std::vector<int> {} : chosen->cpus;
}

struct CacheRecord {
	uint32_t         level = 0;
	uint64_t         size  = 0;
	std::vector<int> cpus;
};

inline std::vector<int> LargestCacheCpus(const std::vector<CacheRecord>& caches) {
	uint32_t top_level = 0;
	for (const auto& cache: caches) {
		if (cache.size != 0 && !cache.cpus.empty()) {
			top_level = std::max(top_level, cache.level);
		}
	}
	const CacheRecord* chosen = nullptr;
	for (const auto& cache: caches) {
		if (cache.level != top_level || cache.size == 0 || cache.cpus.empty()) {
			continue;
		}
		if (chosen == nullptr || cache.size > chosen->size ||
		    (cache.size == chosen->size && cache.cpus.front() < chosen->cpus.front())) {
			chosen = &cache;
		}
	}
	return chosen == nullptr ? std::vector<int> {} : chosen->cpus;
}

struct CoreRecord {
	uint32_t         efficiency = 0;
	std::vector<int> cpus;
};

inline std::vector<int> OneCpuPerCore(const std::vector<CoreRecord>& cores, const std::vector<int>& allowed,
                                      size_t count) {
	struct Pick {
		uint32_t efficiency = 0;
		bool     holds_cpu0 = false;
		int      cpu        = -1;
	};
	std::vector<Pick> picks;
	for (const auto& core: cores) {
		Pick pick {core.efficiency, std::find(core.cpus.begin(), core.cpus.end(), 0) != core.cpus.end(), -1};
		for (const int cpu: core.cpus) {
			if (std::find(allowed.begin(), allowed.end(), cpu) != allowed.end() && (pick.cpu < 0 || cpu < pick.cpu)) {
				pick.cpu = cpu;
			}
		}
		if (pick.cpu >= 0 && std::none_of(picks.begin(), picks.end(), [&](const Pick& other) { return other.cpu == pick.cpu; })) {
			picks.push_back(pick);
		}
	}
	if (count == 0 || picks.size() < count) {
		return {};
	}
	std::stable_sort(picks.begin(), picks.end(), [](const Pick& left, const Pick& right) {
		if (left.efficiency != right.efficiency) {
			return left.efficiency > right.efficiency;
		}
		if (left.holds_cpu0 != right.holds_cpu0) {
			return !left.holds_cpu0;
		}
		return left.cpu < right.cpu;
	});
	std::vector<int> result;
	for (size_t index = 0; index < count; index++) {
		result.push_back(picks[index].cpu);
	}
	return result;
}

inline std::vector<int> EfficiencyCpus(const std::vector<CoreRecord>& cores) {
	uint32_t min_eff = ~uint32_t {0};
	uint32_t max_eff = 0;
	for (const auto& core: cores) {
		if (core.cpus.empty()) continue;
		min_eff = std::min(min_eff, core.efficiency);
		max_eff = std::max(max_eff, core.efficiency);
	}
	if (min_eff >= max_eff) return {};
	std::vector<int> cpus;
	for (const auto& core: cores) {
		if (core.efficiency < max_eff) {
			cpus.insert(cpus.end(), core.cpus.begin(), core.cpus.end());
		}
	}
	std::sort(cpus.begin(), cpus.end());
	cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
	return cpus;
}

inline std::vector<int> EfficiencyCpus(const std::filesystem::path& sys_devices_root) {
	const auto read = [](const std::filesystem::path& path) {
		std::ifstream file(path);
		std::string   text;
		std::getline(file, text);
		return text;
	};
	std::error_code error;
	const auto      atom_path = sys_devices_root / "cpu_atom" / "cpus";
	if (std::filesystem::exists(atom_path, error)) {
		auto cpus = ParseCpuList(read(atom_path));
		if (!cpus.empty()) {
			std::sort(cpus.begin(), cpus.end());
			cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
			return cpus;
		}
	}
	const auto cpu_root = sys_devices_root / "system" / "cpu";
	if (!std::filesystem::exists(cpu_root, error)) return {};
	std::vector<std::pair<int, uint64_t>> capacities;
	uint64_t                              min_cap = ~uint64_t {0};
	uint64_t                              max_cap = 0;
	for (const auto& entry: std::filesystem::directory_iterator(cpu_root, error)) {
		const auto name = entry.path().filename().string();
		if (name.size() < 4 || name.compare(0, 3, "cpu") != 0 ||
		    !std::all_of(name.begin() + 3, name.end(), [](char c) { return c >= '0' && c <= '9'; })) {
			continue;
		}
		const auto cap_path = entry.path() / "cpu_capacity";
		if (!std::filesystem::exists(cap_path, error)) continue;
		const auto text = read(cap_path);
		char*      end  = nullptr;
		const auto cap  = static_cast<uint64_t>(std::strtoull(text.c_str(), &end, 10));
		if (end == text.c_str() || cap == 0) continue;
		const int cpu = std::atoi(name.c_str() + 3);
		capacities.emplace_back(cpu, cap);
		min_cap = std::min(min_cap, cap);
		max_cap = std::max(max_cap, cap);
	}
	if (min_cap >= max_cap) return {};
	std::vector<int> cpus;
	for (const auto& [cpu, cap]: capacities) {
		if (cap < max_cap) cpus.push_back(cpu);
	}
	std::sort(cpus.begin(), cpus.end());
	cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
	return cpus;
}

}

#endif
