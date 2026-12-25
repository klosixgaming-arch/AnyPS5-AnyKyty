#include "graphics/host_gpu/renderer/pipeline/manifestStartup.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineShaderOptions.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineStoreFormat.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <regex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <zstd.h>

using namespace Libs::Graphics;
namespace Recompiler = Libs::Graphics::ShaderRecompiler;
namespace IR         = Recompiler::IR;

int RunEffectsCoverage(int argc, char** argv);

namespace {

std::vector<uint8_t> ReadAll(const char* path) {
	std::ifstream in(path, std::ios::binary);
	return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

bool Graphics(ShaderType stage) {
	return stage == ShaderType::Vertex || stage == ShaderType::Pixel || stage == ShaderType::Mesh;
}

using ImageRoots = std::map<std::string, uint32_t>;

void CountImageRoots(const IR::ResourcePlan& plan, const IR::ResourceSpecialization& shape, ImageRoots& roots,
                     uint32_t& keyed_modules) {
	bool keyed = false;
	for (uint32_t i = 0; i < plan.info.images.size(); ++i) {
		const auto& image  = plan.info.images[i];
		const auto& view   = shape.images[i];
		const bool  direct = image.source < plan.descriptor_sources.size() &&
		                    !plan.descriptor_sources[image.source].indirect_descriptor;
		std::string form;
		if (view.heap) {
			form = direct ? "heap, direct T#" : "heap, table";
		} else if (view.indirect_mapping_offset == IR::RuntimeImageBank) {
			form = image.atomic ? "atomic, one Uint arm in a bank word" : "storage arms in a bank word";
		} else if (view.indirect_search_iterations != 0u) {
			form = "selected candidates";
		} else {
			keyed = true;
			form  = std::string("image fields in the key: ") +
			       (image.atomic                                           ? "atomic"
			        : image.resource_class == IR::ImageResourceClass::Storage ? (image.cube ? "cube storage" : "storage")
			        : image.dimension == Recompiler::Decoder::ImageDimension::Unknown ? "sampled, unknown dimension"
			        : direct                                                    ? "sampled"
			                                                                    : "sampled, indirect");
		}
		roots[form]++;
	}
	keyed_modules += keyed;
}

std::string Refusal(const ManifestModule& module, const std::unordered_map<uint64_t, std::vector<uint32_t>>& code,
                    ImageRoots& roots, uint32_t& keyed_modules) {
	const auto text = code.find(module.code_hash);
	if (text == code.end()) return "code_missing";
	std::span<const uint32_t> back;
	if (module.back_hash != 0) {
		const auto found = code.find(module.back_hash);
		if (found == code.end()) return "back_code_missing";
		back = found->second;
	}
	auto copy = module;
	if (auto* vertex = std::get_if<ShaderVertexInputInfo>(&copy.input)) {
		if (copy.stage == ShaderType::Mesh) vertex->mesh.host_subgroup_size = 32;
		if (vertex->clip_space.enabled) vertex->clip_space.half_extent[0] = vertex->clip_space.half_extent[1] = 8192.0f;
	}
	Recompiler::CompileOptions options;
	std::visit([&](const auto& info) { options = StageCompileOptions(info, 0u); }, copy.input);
	const std::vector<uint32_t> user_data(copy.user_data_count);
	options.generic_graphics = true;
	options.shader_hash      = module.ProgramHash();
	options.user_data        = user_data;
	options.back_code        = back;
	options.dump_ir          = false;
	try {
		auto source = Recompiler::PrepareShaderSource(text->second, options);
		if (source.unsupported_call_pc != UINT32_MAX || !source.calls.empty()) return "calls";
		auto        translated = Recompiler::TranslateProgram(source.decoded, options);
		const auto  plan       = IR::ExtractResourcePlan(translated.program);
		IR::ResourceSpecialization shape;
		const char* reason = "shape";
		if (!IR::GenericGraphicsShape(plan, shape, &reason)) return std::string(reason);
		CountImageRoots(plan, shape, roots, keyed_modules);
		return {};
	} catch (const std::exception& error) {
		return std::string("translation_failed");
	}
}

struct StoredStage {
	ShaderModule module;
	uint64_t     program = 0;
	bool         plain   = false;
};

struct Ranked {
	std::map<std::string, uint32_t> modules;
	std::map<std::string, uint32_t> rank;
	void Order() {
		std::vector<std::pair<uint32_t, std::string>> order;
		for (const auto& [signature, count]: modules) order.emplace_back(count, signature);
		std::ranges::sort(order, std::greater {});
		for (uint32_t i = 0; i < order.size(); ++i) rank[order[i].second] = i;
	}
	[[nodiscard]] uint32_t Of(const std::string& signature) const {
		const auto found = rank.find(signature);
		return found != rank.end() ? found->second : UINT32_MAX;
	}
};

int StoreStudy(const char* path, const std::vector<std::pair<uint64_t, uint64_t>>& pairs) {
	namespace Store = ShaderStoreFormat;
	const auto bytes = ReadAll(path);
	Recompiler::IR::Reader header {std::span<const uint8_t>(bytes)};
	uint64_t               stamp = 0;
	Recompiler::Spirv::Profile profile {};
	uint32_t               limit = 0;
	uint32_t               subgroup_size = 0;
	uint32_t               compute_subgroup_size = 0;
	const auto starts_with_frame = [](std::span<const uint8_t> rest) {
		uint32_t magic = 0;
		if (rest.empty()) return true;
		if (rest.size() < sizeof(Store::Frame) + sizeof(magic)) return false;
		std::memcpy(&magic, rest.data() + sizeof(Store::Frame), sizeof(magic));
		return magic == ZSTD_MAGICNUMBER;
	};
	Store::IoStoreHeader(header, stamp, profile, limit, subgroup_size, compute_subgroup_size);
	if (!header.ok || subgroup_size == 0 || compute_subgroup_size == 0 || !starts_with_frame(header.bytes)) {
		header = Recompiler::IR::Reader {std::span<const uint8_t>(bytes)};
		IR::IoAll(header, stamp, profile, limit);
	}
	if (!header.ok || !starts_with_frame(header.bytes)) {
		std::fprintf(stderr, "%s: unreadable store header\n", path);
		return 3;
	}
	std::unordered_map<uint64_t, StoredStage> modules;
	std::vector<GraphicsPipelineKey>          pipelines;
	uint32_t                                  frames = 0, unreadable = 0;
	for (auto rest = header.bytes; rest.size() >= sizeof(Store::Frame);) {
		Store::Frame frame;
		std::memcpy(&frame, rest.data(), sizeof(frame));
		if (rest.size() - sizeof(frame) < frame.compressed_size) break;
		const auto           compressed = rest.subspan(sizeof(frame), frame.compressed_size);
		std::vector<uint8_t> raw;
		rest = rest.subspan(sizeof(frame) + frame.compressed_size);
		++frames;
		if (!Store::DecodeShaderStoreFrame(frame, compressed, raw)) {
			++unreadable;
			continue;
		}
		Recompiler::IR::Reader reader {std::span<const uint8_t>(raw)};
		Store::Record          type = Store::Record::Module;
		Recompiler::IR::IoAll(reader, type);
		if (type == Store::Record::Module) {
			ShaderProgramKey      key;
			StoredStage           stage;
			std::vector<uint8_t>  plan;
			std::vector<uint32_t> spirv, plain;
			Store::IoStoreModule(reader, key, stage.module, plan, spirv, plain);
			if (!reader.ok) {
				++unreadable;
				continue;
			}
			stage.program            = key.hash;
			stage.plain              = !plain.empty();
			stage.module.spirv_words = static_cast<uint32_t>(spirv.size());
			modules.emplace(stage.module.id, std::move(stage));
		} else if (type == Store::Record::GraphicsPipeline) {
			GraphicsPipelineKey key {};
			reader.Raw(&key, sizeof(key));
			if (reader.ok) pipelines.push_back(key);
		}
	}
	ShaderModule no_vertex, no_pixel;
	no_vertex.info.stage = ShaderType::Vertex;
	no_pixel.info.stage  = ShaderType::Pixel;
	const auto vertex_signature = [&](const ShaderModule& vertex) {
		return GraphicsLayoutKey({&vertex, nullptr, nullptr, &no_pixel}, false);
	};
	const auto pixel_signature = [&](const ShaderModule& pixel) {
		return GraphicsLayoutKey({&no_vertex, nullptr, nullptr, &pixel}, false);
	};
	Ranked   vertex, pixel;
	uint32_t generic_vertex = 0, generic_pixel = 0, plain_pixel = 0;
	for (const auto& [id, stage]: modules) {
		const auto& info = stage.module.info;
		if (!info.bindings.generic_graphics) continue;
		if (info.stage == ShaderType::Vertex) {
			++generic_vertex;
			vertex.modules[vertex_signature(stage.module)]++;
		} else if (info.stage == ShaderType::Pixel) {
			++generic_pixel;
			plain_pixel += stage.plain;
			pixel.modules[pixel_signature(stage.module)]++;
		}
	}
	vertex.Order();
	pixel.Order();
	std::printf("store %s: %u frames (%u unreadable), %zu modules, %zu graphics pipelines\n", path, frames, unreadable,
	            modules.size(), pipelines.size());
	std::printf("generic modules: %u vertex with %zu layout signatures, %u pixel (%u with a plain form) with %zu "
	            "layout signatures\n",
	            generic_vertex, vertex.modules.size(), generic_pixel, plain_pixel, pixel.modules.size());
	const auto share = [](const Ranked& ranked, uint32_t top, uint32_t total) {
		uint32_t covered = 0;
		for (const auto& [signature, count]: ranked.modules) covered += ranked.Of(signature) < top ? count : 0;
		return total != 0 ? 100.0 * covered / total : 0.0;
	};
	for (const uint32_t top: {1u, 2u, 4u, 8u, 16u}) {
		std::printf("  top %2u signatures: %5.1f %% of generic vertex modules, %5.1f %% of generic pixel modules\n", top,
		            share(vertex, top, generic_vertex), share(pixel, top, generic_pixel));
	}
	std::map<std::tuple<bool, bool, uint32_t, bool, bool, uint32_t>, uint32_t> raster;
	std::map<std::tuple<uint32_t, bool, bool>, uint32_t>                       fragment;
	std::array<uint32_t, 5>                                                    covered_pairs {}, covered_fragment {},
	    covered_raster {};
	uint32_t                                                                   generic_pipelines = 0;
	std::unordered_set<uint64_t>                                               drawn_pixel, drawn_vertex;
	for (const auto& key: pipelines) {
		const auto vs = modules.find(key.stage_ids[0]);
		const auto ps = modules.find(key.stage_ids[3]);
		if (vs == modules.end() || ps == modules.end() || key.stage_ids[1] != 0 || key.stage_ids[2] != 0) continue;
		const bool generic = vs->second.module.info.bindings.generic_graphics || ps->second.module.info.bindings.generic_graphics;
		if (!generic) continue;
		++generic_pipelines;
		drawn_vertex.insert(vs->first);
		drawn_pixel.insert(ps->first);
		const auto& params = key.static_params;
		raster[{params.negative_one_to_one, params.depth_clip_enable, params.patch_control_points, params.merged_hull,
		        params.provoking_vtx_last, static_cast<uint32_t>(params.polygon_mode)}]++;
		fragment[{params.samples, params.sample_shading_enable, params.alpha_to_coverage_enable}]++;
		const auto vertex_rank = vertex.Of(vertex_signature(vs->second.module));
		const auto pixel_rank  = pixel.Of(pixel_signature(ps->second.module));
		uint32_t   slot        = 0;
		for (const uint32_t top: {1u, 2u, 4u, 8u, 16u}) {
			covered_fragment[slot] += vertex_rank < top;
			covered_raster[slot] += pixel_rank < top;
			covered_pairs[slot++] += vertex_rank < top && pixel_rank < top;
		}
	}
	const auto mode_share = [&](const auto& counts) {
		uint32_t best = 0;
		for (const auto& [state, count]: counts) best = std::max(best, count);
		return generic_pipelines != 0 ? 100.0 * best / generic_pipelines : 0.0;
	};
	std::printf("recorded generic or mixed pipelines without tessellation: %u; %zu pre-rasterization states (the most "
	            "common covers %.1f %%), %zu fragment shader states (the most common covers %.1f %%)\n",
	            generic_pipelines, raster.size(), mode_share(raster), fragment.size(), mode_share(fragment));
	uint32_t slot = 0;
	for (const uint32_t top: {1u, 2u, 4u, 8u, 16u}) {
		const auto percent = [&](uint32_t value) { return generic_pipelines != 0 ? 100.0 * value / generic_pipelines : 0.0; };
		std::printf("  top %2u: fragment shader library ahead (vertex signature in the top) %5.1f %%, pre-rasterization "
		            "library ahead (pixel signature in the top) %5.1f %%, both %5.1f %%\n",
		            top, percent(covered_fragment[slot]), percent(covered_raster[slot]), percent(covered_pairs[slot]));
		++slot;
	}
	uint32_t undrawn_vertex = 0, undrawn_pixel = 0;
	for (const auto& [id, stage]: modules) {
		if (!stage.module.info.bindings.generic_graphics) continue;
		undrawn_vertex += stage.module.info.stage == ShaderType::Vertex && !drawn_vertex.contains(id);
		undrawn_pixel += stage.module.info.stage == ShaderType::Pixel && !drawn_pixel.contains(id);
	}
	std::printf("generic modules in no recorded pipeline: %u vertex, %u pixel\n", undrawn_vertex, undrawn_pixel);
	{
		uint32_t exact_vertex = 0, all_pixel = 0, pixel_plain = 0;
		uint64_t exact_vertex_words = 0;
		for (const auto& [id, stage]: modules) {
			const auto& info = stage.module.info;
			if (info.stage == ShaderType::Vertex && !info.bindings.generic_graphics) {
				++exact_vertex;
				exact_vertex_words += stage.module.spirv_words;
			}
			if (info.stage == ShaderType::Pixel) {
				++all_pixel;
				pixel_plain += stage.plain;
			}
		}
		std::unordered_set<uint64_t> pair_vertex;
		std::set<std::pair<uint64_t, std::tuple<bool, bool, uint32_t, bool, bool, uint32_t>>> vertex_states;
		for (const auto& key: pipelines) {
			const auto vs = modules.find(key.stage_ids[0]);
			const auto ps = modules.find(key.stage_ids[3]);
			if (vs == modules.end() || ps == modules.end() || key.stage_ids[1] != 0 || key.stage_ids[2] != 0) continue;
			if (!vs->second.module.info.bindings.generic_graphics && !ps->second.module.info.bindings.generic_graphics) continue;
			pair_vertex.insert(vs->first);
			const auto& params = key.static_params;
			vertex_states.insert({vs->first, {params.negative_one_to_one, params.depth_clip_enable, params.patch_control_points,
			                                  params.merged_hull, params.provoking_vtx_last,
			                                  static_cast<uint32_t>(params.polygon_mode)}});
		}
		std::printf("with one descriptor set per stage: fragment shader libraries = %u generic pixel modules (one fs "
		            "state); pre-rasterization libraries = %u generic vertex modules, %zu vertex modules (exact or "
		            "generic) in recorded generic or mixed pairs, %zu (vertex module, rasterization state) in those "
		            "pairs; %u exact vertex modules in the store (%.0f words avg); %u pixel modules in all\n",
		            generic_pixel, generic_vertex, pair_vertex.size(), vertex_states.size(), exact_vertex,
		            exact_vertex != 0 ? static_cast<double>(exact_vertex_words) / exact_vertex : 0.0, all_pixel);
	}
	uint64_t pixel_words = 0, vertex_words = 0;
	for (const auto& [id, stage]: modules) {
		if (!stage.module.info.bindings.generic_graphics) continue;
		if (stage.module.info.stage == ShaderType::Pixel) pixel_words += stage.module.spirv_words;
		if (stage.module.info.stage == ShaderType::Vertex) vertex_words += stage.module.spirv_words;
	}
	std::printf("generic SPIR-V: pixel %.0f words avg, vertex %.0f words avg\n",
	            generic_pixel != 0 ? static_cast<double>(pixel_words) / generic_pixel : 0.0,
	            generic_vertex != 0 ? static_cast<double>(vertex_words) / generic_vertex : 0.0);
	for (const auto& [vertex_program, pixel_program]: pairs) {
		for (const auto& [id, stage]: modules) {
			const auto& info = stage.module.info;
			if (!info.bindings.generic_graphics) {
				if (stage.program == vertex_program || info.shader_hash == vertex_program) {
					std::printf("  vertex %016llx: exact module in the store (stage %u)\n",
					            static_cast<unsigned long long>(vertex_program), static_cast<uint32_t>(info.stage));
				}
				continue;
			}
			if (info.stage == ShaderType::Vertex && (stage.program == vertex_program || info.shader_hash == vertex_program)) {
				std::printf("  vertex %016llx: generic module, signature rank %u, %u SPIR-V words\n",
				            static_cast<unsigned long long>(vertex_program), vertex.Of(vertex_signature(stage.module)),
				            stage.module.spirv_words);
			}
			if (info.stage == ShaderType::Pixel && stage.program == pixel_program) {
				std::printf("  pixel %016llx: generic module, signature rank %u, plain form %d, %u SPIR-V words\n",
				            static_cast<unsigned long long>(pixel_program), pixel.Of(pixel_signature(stage.module)),
				            stage.plain ? 1 : 0, stage.module.spirv_words);
			}
		}
	}
	return 0;
}

}

int main(int argc, char** argv) {
	if (argc >= 2 && std::strcmp(argv[1], "--effects-coverage") == 0) return RunEffectsCoverage(argc, argv);
	IR::ConfigureRecompiler();
	for (int i = 1; i + 1 < argc; ++i) {
		if (std::strcmp(argv[i], "--store") != 0) continue;
		std::vector<std::pair<uint64_t, uint64_t>> pairs;
		for (int j = 1; j + 1 < argc; ++j) {
			if (std::strcmp(argv[j], "--pair") != 0) continue;
			const std::string pair = argv[j + 1];
			const auto        colon = pair.find(':');
			if (colon == std::string::npos) return 2;
			pairs.emplace_back(std::stoull(pair.substr(0, colon), nullptr, 16), std::stoull(pair.substr(colon + 1), nullptr, 16));
		}
		return StoreStudy(argv[i + 1], pairs);
	}
	bool                     all_generic_only = false;
	bool                     gate             = false;
	size_t                   list             = 0;
	std::vector<std::string> logs;
	std::vector<std::string> sessions;
	std::vector<std::string> paths;
	for (int i = 1; i < argc; ++i) {
		if (std::strcmp(argv[i], "--all-generic-only") == 0) all_generic_only = true;
		else if (std::strcmp(argv[i], "--gate") == 0) gate = true;
		else if (std::strcmp(argv[i], "--list") == 0 && i + 1 < argc) list = std::stoul(argv[++i]);
		else if (std::strcmp(argv[i], "--log") == 0 && i + 1 < argc) logs.emplace_back(argv[++i]);
		else if (std::strcmp(argv[i], "--session") == 0 && i + 1 < argc) sessions.emplace_back(argv[++i]);
		else paths.emplace_back(argv[i]);
	}
	if (paths.size() < 2) {
		std::fprintf(stderr, "usage: kyty_graphics_bench <store.code> <manifest.kpm>... [--all-generic-only] [--gate] "
		                     "[--list N] [--log stderr.log]... [--session recorded.kpm]...\n");
		return 2;
	}
	const auto store = ReadAll(paths.front().c_str());
	std::unordered_map<uint64_t, std::vector<uint32_t>> code;
	for (size_t at = 8; at + 16 <= store.size();) {
		uint64_t digest = 0;
		uint32_t words  = 0;
		uint32_t packed = 0;
		std::memcpy(&digest, store.data() + at, 8);
		std::memcpy(&words, store.data() + at + 8, 4);
		std::memcpy(&packed, store.data() + at + 12, 4);
		at += 16;
		if (at + packed > store.size()) break;
		std::vector<uint32_t> text(words);
		if (ZSTD_decompress(text.data(), words * 4ull, store.data() + at, packed) == words * 4ull)
			code.emplace(digest, std::move(text));
		at += packed;
	}

	PipelineManifest                       all;
	std::unordered_map<uint64_t, uint32_t> module_index;
	std::unordered_map<uint64_t, uint32_t> pipeline_index;
	std::unordered_set<uint32_t>           mixed_float_modes;
	std::vector<uint32_t>                  generic_of;
	std::vector<ManifestPipeline>          recorded;
	std::unordered_set<uint64_t>           recorded_ids;
	for (size_t file = 1; file < paths.size(); ++file) {
		PipelineManifest         loaded;
		uint32_t                 skipped = 0;
		std::vector<std::string> unlinked;
		if (!LoadManifest(ReadAll(paths[file].c_str()), loaded, &skipped, &unlinked)) {
			std::fprintf(stderr, "%s does not load\n", paths[file].c_str());
			return 3;
		}
		std::printf("manifest %s: %zu modules, %zu pipelines, %u records left out, %zu unlinked pipelines\n",
		            paths[file].c_str(), loaded.modules.size(), loaded.pipelines.size(), skipped, unlinked.size());
		std::vector<uint32_t> exact, generic;
		MergeLoadedManifest(all, module_index, pipeline_index, mixed_float_modes, loaded, true, {}, &exact, &generic);
		generic_of.resize(all.modules.size(), ManifestNoStage);
		for (size_t i = 0; i < exact.size(); ++i) generic_of[exact[i]] = generic[i];
		for (const auto& pipeline: loaded.pipelines) {
			if (recorded_ids.insert(ManifestPipelineIdentity(pipeline)).second) recorded.push_back(pipeline);
		}
	}
	generic_of.resize(all.modules.size(), ManifestNoStage);

	std::vector<int8_t>             accepted(all.modules.size(), -1);
	std::vector<std::string>        refusal_of(all.modules.size());
	std::map<std::string, uint32_t> refusal_counts;
	ImageRoots                      image_roots;
	uint32_t                        keyed_modules = 0;
	for (uint32_t i = 0; i < all.modules.size(); ++i) {
		const auto& module = all.modules[i];
		if (!Graphics(module.stage) || !module.generic_graphics) continue;
		const auto reason = Refusal(module, code, image_roots, keyed_modules);
		accepted[i]       = reason.empty() ? 1 : 0;
		refusal_of[i]     = reason;
		refusal_counts[reason.empty() ? "accepted" : reason]++;
	}
	const auto generic_stage = [&](uint32_t index) {
		return index != ManifestNoStage && all.modules[index].generic_graphics;
	};

	std::vector<uint32_t> served_by(generic_of.size(), ManifestNoStage);
	for (uint32_t i = 0; i < generic_of.size(); ++i)
		if (ManifestServedByGenericForm(all.modules[i])) served_by[i] = generic_of[i];
	std::unordered_set<uint64_t> prepared, all_ids;
	for (const auto& pipeline: all.pipelines) all_ids.insert(ManifestPipelineIdentity(pipeline));
	const auto accepted_generic = [&](uint32_t generic) { return accepted[generic] == 1; };
	const auto superseded_by    = [&](const ManifestPipeline& pipeline) {
		return ExactStagesSuperseded(pipeline.stages, served_by, accepted_generic,
		                             [&](const std::array<uint32_t, 4>& stages) {
			                             auto upgraded   = pipeline;
			                             upgraded.stages = stages;
			                             return all_ids.contains(ManifestPipelineIdentity(upgraded));
		                             });
	};
	uint32_t                     skipped_refused = 0, skipped_mixed = 0, candidates = 0, superseded = 0;
	std::set<uint32_t>           exact_before, exact_after;
	const auto                   exact_graphics = [&](const ManifestPipeline& pipeline, std::set<uint32_t>& into) {
		for (const auto stage: pipeline.stages) {
			if (stage != ManifestNoStage && Graphics(all.modules[stage].stage) && !all.modules[stage].generic_graphics)
				into.insert(stage);
		}
	};
	for (const auto& pipeline: all.pipelines) {
		const auto id        = ManifestPipelineIdentity(pipeline);
		const bool candidate = !recorded_ids.contains(id);
		candidates += candidate;
		bool refused = false, all_generic = true;
		for (const auto stage: pipeline.stages) {
			if (stage == ManifestNoStage) continue;
			refused |= generic_stage(stage) && accepted[stage] == 0;
			all_generic &= generic_stage(stage);
		}
		if (refused) {
			++skipped_refused;
			continue;
		}
		if (candidate && all_generic_only && !all_generic) {
			++skipped_mixed;
			continue;
		}
		exact_graphics(pipeline, exact_before);
		if (superseded_by(pipeline)) {
			++superseded;
			continue;
		}
		exact_graphics(pipeline, exact_after);
		prepared.insert(id);
	}
	const auto exact_split = [&](const std::set<uint32_t>& modules) {
		uint32_t vertex = 0, pixel = 0, with_generic = 0, runtime = 0;
		for (const auto stage: modules) {
			(all.modules[stage].stage == ShaderType::Pixel ? pixel : vertex)++;
			with_generic += generic_of[stage] != ManifestNoStage && accepted[generic_of[stage]] == 1;
			runtime += all.modules[stage].runtime_samplers || all.modules[stage].runtime_buffers;
		}
		return std::tuple {vertex, pixel, with_generic, runtime};
	};
	{
		const auto [vertex_before, pixel_before, generic_before, runtime_before] = exact_split(exact_before);
		const auto [vertex_after, pixel_after, generic_after, runtime_after]    = exact_split(exact_after);
		std::printf("exact stages served by their accepted generic forms: %u pipelines no longer prepared; exact "
		            "graphics stages prepared %zu -> %zu (vertex or mesh %u -> %u, pixel %u -> %u; with an accepted "
		            "generic form %u -> %u; run-time sampler or buffer recipes, kept, %u -> %u)\n",
		            superseded, exact_before.size(), exact_after.size(), vertex_before, vertex_after, pixel_before,
		            pixel_after, generic_before, generic_after, runtime_before, runtime_after);
	}

	uint32_t                               graphics = 0, gg_without_exact = 0, plain = 0, served_generic = 0;
	std::unordered_set<uint64_t>           reachable;
	std::map<std::string, uint32_t>        missing_kinds;
	std::unordered_map<uint64_t, uint32_t> missing_by_pixel;
	std::vector<std::string>               listed;
	for (const auto& pipeline: recorded) {
		if (pipeline.stages[0] == ManifestNoStage || !Graphics(all.modules[pipeline.stages[0]].stage)) continue;
		++graphics;
		plain += pipeline.plain_pixel;
		std::array<std::vector<uint32_t>, 4> options;
		bool                                 has_gg = false;
		for (size_t slot = 0; slot < 4; ++slot) {
			const auto stage = pipeline.stages[slot];
			if (stage == ManifestNoStage) {
				options[slot] = {ManifestNoStage};
				continue;
			}
			if (generic_stage(stage)) {
				has_gg = true;
				if (accepted[stage] != 0) options[slot].push_back(stage);
				continue;
			}
			options[slot].push_back(stage);
			const auto generic = generic_of[stage];
			if (generic != ManifestNoStage && accepted[generic] == 1) options[slot].push_back(generic);
		}
		gg_without_exact += has_gg;
		for (const auto a: options[0])
			for (const auto b: options[1])
				for (const auto c: options[2])
					for (const auto d: options[3]) {
						auto combination   = pipeline;
						combination.stages = {a, b, c, d};
						const auto id      = ManifestPipelineIdentity(combination);
						if (!reachable.insert(id).second || prepared.contains(id)) continue;
						if (superseded_by(combination)) {
							++served_generic;
							continue;
						}
						uint32_t generic_stages = 0, present = 0;
						for (const auto stage: combination.stages) {
							present += stage != ManifestNoStage;
							generic_stages += generic_stage(stage);
						}
						const bool linkable = a != ManifestNoStage && d != ManifestNoStage;
						const auto kind = std::string(generic_stages == present ? "all-generic" : generic_stages ? "mixed" : "exact") +
						                  (linkable ? "" : " whole-no-pixel");
						missing_kinds[kind]++;
						if (d != ManifestNoStage) missing_by_pixel[all.modules[d].ProgramHash()]++;
						if (listed.size() < list) {
							char line[160];
							std::snprintf(line, sizeof(line), "  %s v=%016llx p=%016llx", kind.c_str(),
							              static_cast<unsigned long long>(all.modules[a].ProgramHash()),
							              static_cast<unsigned long long>(d != ManifestNoStage ? all.modules[d].ProgramHash() : 0u));
							listed.emplace_back(line);
						}
					}
	}

	uint32_t missing = 0;
	for (const auto& [kind, value]: missing_kinds) missing += value;
	std::printf("merged as the startup does: %zu modules, %zu pipelines (%u derived)\n", all.modules.size(),
	            all.pipelines.size(), candidates);
	std::printf("generic graphics modules translated: %u\n", [&] {
		uint32_t total = 0;
		for (const auto& [reason, value]: refusal_counts) total += value;
		return total;
	}());
	for (const auto& [reason, value]: refusal_counts) std::printf("  %-40s %u\n", reason.c_str(), value);
	{
		uint32_t roots = 0, keyed = 0;
		for (const auto& [form, value]: image_roots) {
			roots += value;
			keyed += form.starts_with("image fields in the key") ? value : 0u;
		}
		std::printf("image roots of the accepted generic graphics modules: %u, %u with image fields in the library key "
		            "(%u modules)\n",
		            roots, keyed, keyed_modules);
		for (const auto& [form, value]: image_roots) std::printf("  %-50s %u\n", form.c_str(), value);
	}
	std::printf("recorded graphics pipelines: %u (%u plain, %u with a recorded generic stage and no exact fallback "
	            "in that record)\n",
	            graphics, plain, gg_without_exact);
	std::printf("pipelines left out of the prepared set: %u with a refused generic stage, %u derived mixed pipelines "
	            "dropped by --all-generic-only\n",
	            skipped_refused, skipped_mixed);
	std::printf("stage-form combinations: %zu reachable, %zu prepared, %u served by the accepted generic forms of "
	            "their exact stages, %u not prepared\n",
	            reachable.size(), reachable.size() - missing - served_generic, served_generic, missing);
	for (const auto& [kind, value]: missing_kinds) std::printf("  %-28s %u\n", kind.c_str(), value);
	for (const auto& line: listed) std::puts(line.c_str());
	std::printf("this is a lower bound: it does not model the sampler and image budgets, specialization_does_not_fit, "
	            "mesh shading being off, module or pipeline creation failures, nor exact variants that no manifest "
	            "records yet\n");

	std::vector<ShaderModule> fake;
	const auto                modules_of = [&](const ManifestPipeline& pipeline, GraphicsPipelineKey& key) {
		if (fake.size() < all.modules.size()) {
			const auto first = fake.size();
			fake.resize(all.modules.size());
			for (size_t i = first; i < fake.size(); ++i) {
				fake[i].id                                = i + 1;
				fake[i].info.stage                        = all.modules[i].stage;
				fake[i].info.bindings.generic_graphics    = all.modules[i].generic_graphics;
			}
		}
		std::array<const ShaderModule*, 4> stages {};
		key = pipeline.key;
		for (size_t slot = 0; slot < 4; ++slot) {
			const auto stage    = pipeline.stages[slot];
			stages[slot]        = stage != ManifestNoStage ? &fake[stage] : nullptr;
			key.stage_ids[slot] = stage != ManifestNoStage ? stage + 1u : 0u;
		}
		return stages;
	};
	std::map<std::array<uint32_t, 4>, uint64_t> layouts;
	const auto layout_of = [&](const ManifestPipeline& pipeline) {
		const auto id = layouts.try_emplace(pipeline.stages, layouts.size() + 1).first->second;
		return vk::PipelineLayout(reinterpret_cast<VkPipelineLayout>(static_cast<uintptr_t>(id)));
	};
	std::unordered_set<GraphicsPipelineKey, PipelineCache::GraphicsPipelineKeyHash> startup_keys;
	std::unordered_set<std::string> pre_rasterization, fragment_shader;
	uint32_t                        wanting = 0;
	for (const auto& pipeline: all.pipelines) {
		if (!prepared.contains(ManifestPipelineIdentity(pipeline))) continue;
		GraphicsPipelineKey key {};
		const auto          stages = modules_of(pipeline, key);
		startup_keys.insert(key);
		if (!RecordedLibrariesWanted(stages)) continue;
		++wanting;
		const auto layout = layout_of(pipeline);
		pre_rasterization.insert(LibraryPartKey(PipelineLibraryPart::PreRasterization, key, stages, layout));
		fragment_shader.insert(LibraryPartKey(PipelineLibraryPart::FragmentShader, key, stages, layout));
	}
	std::printf("startup libraries ahead: %u generic or mixed pipelines need %zu pre-rasterization and %zu fragment "
	            "shader libraries (layout counted per stage set, an upper bound)\n",
	            wanting, pre_rasterization.size(), fragment_shader.size());
	{
		using Raster   = std::tuple<uint32_t, uint32_t, uint32_t, bool, bool, uint32_t, bool, bool, uint32_t>;
		using Fragment = std::tuple<uint32_t, uint32_t, bool, bool>;
		uint32_t whole_exact = 0, whole_no_pixel = 0, whole_other = 0;
		std::set<Raster>                                                                raster, raster_exact;
		std::set<Fragment>                                                              fragment, fragment_exact;
		std::unordered_set<uint64_t>                                                    vertex_programs, pixel_programs;
		std::unordered_set<uint32_t>                                                    vertex_modules, pixel_modules;
		std::map<std::string, std::pair<std::set<uint32_t>, std::set<uint32_t>>>       exact_causes;
		std::unordered_set<GraphicsPipelineKey, PipelineCache::GraphicsPipelineKeyHash> whole;
		uint32_t                                                                        library_pipelines = 0;
		const auto exact_cause = [&](uint32_t stage) -> std::string {
			const auto generic = generic_of[stage];
			if (generic == ManifestNoStage) return "no generic record";
			if (accepted[generic] == 1) return "generic accepted, exact kept by its recorded pipeline";
			return "generic refused: " + refusal_of[generic];
		};
		for (const auto& pipeline: all.pipelines) {
			if (!prepared.contains(ManifestPipelineIdentity(pipeline))) continue;
			const auto vertex = pipeline.stages[0];
			const auto pixel  = pipeline.stages[3];
			if (vertex == ManifestNoStage || !Graphics(all.modules[vertex].stage)) continue;
			GraphicsPipelineKey key {};
			const auto          stages = modules_of(pipeline, key);
			if (!RecordedLibrariesWanted(stages)) {
				if (whole.insert(key).second) {
					const bool any_generic = std::ranges::any_of(pipeline.stages, [&](uint32_t stage) {
						return stage != ManifestNoStage && all.modules[stage].generic_graphics;
					});
					(!any_generic ? whole_exact : pixel == ManifestNoStage ? whole_no_pixel : whole_other)++;
				}
				continue;
			}
			++library_pipelines;
			const auto& params = pipeline.key.static_params;
			const Raster pr {pipeline.stages[0], pipeline.stages[1], pipeline.stages[2], params.negative_one_to_one,
			                 params.depth_clip_enable, params.patch_control_points, params.merged_hull,
			                 params.provoking_vtx_last, static_cast<uint32_t>(params.polygon_mode)};
			raster.insert(pr);
			bool exact_raster = false;
			for (size_t slot = 0; slot < 3; ++slot) {
				const auto stage = pipeline.stages[slot];
				if (stage == ManifestNoStage || all.modules[stage].generic_graphics) continue;
				exact_raster = true;
				exact_causes[exact_cause(stage)].first.insert(stage);
			}
			if (exact_raster) raster_exact.insert(pr);
			vertex_programs.insert(all.modules[vertex].ProgramHash());
			vertex_modules.insert(vertex);
			if (pixel == ManifestNoStage) continue;
			const auto* pixel_input = std::get_if<ShaderPixelInputInfo>(&all.modules[pixel].input);
			const bool  reads_samples =
			    pixel_input != nullptr && pixel_input->ps_sample_shading;
			const Fragment fs = FragmentLibraryMultisample(params, reads_samples)
			                        ? Fragment {pixel, params.samples, params.sample_shading_enable,
			                                    params.alpha_to_coverage_enable}
			                        : Fragment {pixel, 0u, false, false};
			fragment.insert(fs);
			if (!all.modules[pixel].generic_graphics) {
				fragment_exact.insert(fs);
				exact_causes[exact_cause(pixel)].second.insert(pixel);
			}
			pixel_programs.insert(all.modules[pixel].ProgramHash());
			pixel_modules.insert(pixel);
		}
		std::printf("libraries keyed as the runtime keys them (the stage modules of the part, which fix its layout, and "
		            "the part's static state): %u generic or mixed pipelines need pr %zu (%zu with an exact stage) and "
		            "fs %zu (%zu with an exact pixel stage); %zu vertex or mesh modules of %zu programs, %zu pixel modules "
		            "of %zu programs; plus %zu exact pipelines built whole\n",
		            library_pipelines, raster.size(), raster_exact.size(), fragment.size(), fragment_exact.size(),
		            vertex_modules.size(), vertex_programs.size(), pixel_modules.size(), pixel_programs.size(), whole.size());
		std::printf("exact pipelines built whole: %u with only exact stages, %u generic without a pixel stage, %u "
		            "other\n",
		            whole_exact, whole_no_pixel, whole_other);
		std::printf("exact stage modules in those libraries, by cause (vertex or mesh, pixel):\n");
		for (const auto& [cause, modules]: exact_causes)
			std::printf("  %-70s %zu %zu\n", cause.c_str(), modules.first.size(), modules.second.size());
	}
	for (const auto& path: sessions) {
		PipelineManifest loaded;
		if (!LoadManifest(ReadAll(path.c_str()), loaded)) {
			std::fprintf(stderr, "%s does not load\n", path.c_str());
			return 3;
		}
		const auto merged_from = all.pipelines.size();
		MergeLoadedManifest(all, module_index, pipeline_index, mixed_float_modes, loaded, true, {});
		auto session_pipelines = loaded.pipelines;
		session_pipelines.insert(session_pipelines.end(), all.pipelines.begin() + static_cast<std::ptrdiff_t>(merged_from),
		                         all.pipelines.end());
		uint32_t fresh = 0, linked = 0, pr_only = 0, fs_only = 0;
		std::unordered_set<GraphicsPipelineKey, PipelineCache::GraphicsPipelineKeyHash> seen;
		for (const auto& pipeline: session_pipelines) {
			GraphicsPipelineKey key {};
			const auto          stages = modules_of(pipeline, key);
			if (!RecordedLibrariesWanted(stages) || startup_keys.contains(key) || !seen.insert(key).second) continue;
			++fresh;
			const auto layout = layout_of(pipeline);
			const bool pr = pre_rasterization.contains(LibraryPartKey(PipelineLibraryPart::PreRasterization, key, stages, layout));
			const bool fs = fragment_shader.contains(LibraryPartKey(PipelineLibraryPart::FragmentShader, key, stages, layout));
			linked += pr && fs;
			pr_only += pr && !fs;
			fs_only += fs && !pr;
			if (list != 0) {
				uint32_t same_vertex = 0, same_pixel = 0, same_pair = 0;
				std::string differs;
				for (const auto& other: all.pipelines) {
					if (!prepared.contains(ManifestPipelineIdentity(other))) continue;
					const bool vertex = other.stages[0] == pipeline.stages[0] && other.stages[1] == pipeline.stages[1] &&
					                    other.stages[2] == pipeline.stages[2];
					const bool pixel = other.stages[3] == pipeline.stages[3];
					same_vertex += vertex;
					same_pixel += pixel;
					if (!vertex || !pixel) continue;
					++same_pair;
					const auto& a = other.key.static_params;
					const auto& b = pipeline.key.static_params;
					if (differs.empty()) {
						if (a.negative_one_to_one != b.negative_one_to_one) differs += " clip_range";
						if (a.depth_clip_enable != b.depth_clip_enable) differs += " depth_clip";
						if (a.patch_control_points != b.patch_control_points) differs += " patch";
						if (a.merged_hull != b.merged_hull) differs += " merged_hull";
						if (a.provoking_vtx_last != b.provoking_vtx_last) differs += " provoking";
						if (a.polygon_mode != b.polygon_mode) differs += " polygon";
						if (a.samples != b.samples) differs += " samples";
						if (a.sample_shading_enable != b.sample_shading_enable) differs += " sample_shading";
						if (a.alpha_to_coverage_enable != b.alpha_to_coverage_enable) differs += " a2c";
						if (differs.empty()) differs = " none";
					}
				}
				const auto hash = [&](uint32_t stage) {
					return static_cast<unsigned long long>(stage != ManifestNoStage ? all.modules[stage].ProgramHash() : 0u);
				};
				std::printf("  state v=%016llx%s p=%016llx%s: startup pipelines with this vertex stage %u, this pixel "
				            "stage %u, both %u; first pair differs by%s; pr %d fs %d\n",
				            hash(pipeline.stages[0]),
				            pipeline.stages[0] != ManifestNoStage && all.modules[pipeline.stages[0]].generic_graphics ? "(gg)" : "",
				            hash(pipeline.stages[3]),
				            pipeline.stages[3] != ManifestNoStage && all.modules[pipeline.stages[3]].generic_graphics ? "(gg)" : "",
				            same_vertex, same_pixel, same_pair, differs.empty() ? " -" : differs.c_str(), pr, fs);
			}
		}
		std::printf("session %s (with the generic forms the startup derives from it): %u generic or mixed render "
		            "states not prepared at startup; %u find both their pre-rasterization and fragment shader "
		            "libraries built at startup (vi and fo built at the draw, then a link; a lower bound), %u only the "
		            "pre-rasterization one, %u only the fragment shader one, %u neither\n",
		            path.c_str(), fresh, linked, pr_only, fs_only, fresh - linked - pr_only - fs_only);
	}

	if (!logs.empty()) {
		const std::regex wait(R"(\[kyty-gpl\] stall ([0-9.]+) s (graphics-\S+) 0x([0-9a-f]{16}).* cause=(\S+))");
		const std::regex compile(R"(\[kyty-driver-pipeline\] kind=graphics .*event=compile_required)");
		for (const auto& path: logs) {
			std::ifstream in(path);
			std::map<std::string, std::pair<uint32_t, double>> causes;
			uint32_t explained = 0, library = 0, compiles = 0;
			bool     drawing  = false;
			for (std::string line; std::getline(in, line);) {
				if (line.find("[kyty-startup] first_draw") != std::string::npos) drawing = true;
				std::smatch match;
				if (drawing && std::regex_search(line, compile)) ++compiles;
				if (!std::regex_search(line, match, wait)) continue;
				auto family = match[4].str();
				family      = family.substr(0, family.find('('));
				auto& entry = causes[family];
				entry.first++;
				entry.second += std::stod(match[1].str());
				if (family.starts_with("library-missing:generic-pipeline")) {
					++library;
					explained += missing_by_pixel.contains(std::stoull(match[3].str(), nullptr, 16));
				}
			}
			std::printf("log %s: %u graphics driver compilations after the first draw\n", path.c_str(), compiles);
			for (const auto& [family, entry]: causes)
				std::printf("  %-60s %4u waits %8.1f s\n", family.c_str(), entry.first, entry.second);
			std::printf("  library-missing:generic-pipeline waits whose pixel program has an unprepared combination: "
			            "%u of %u\n", explained, library);
		}
	}
	return gate && missing != 0 ? 1 : 0;
}
