#include "common/frameProfileReport.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <optional>
#include <system_error>
#include <utility>

#include <fmt/format.h>

namespace Common::FrameProfile {

namespace {

constexpr size_t   MaxSamples  = size_t {1} << 20u;
constexpr size_t   WorstCount  = 5;
constexpr uint64_t LiveSeconds = 60;
constexpr int      FlameWidth  = 1200;
constexpr int      FlamePad    = 12;
constexpr int      FlameRow    = 20;
constexpr int      FlameBox    = 18;
constexpr int      FlameTextX  = 5;
constexpr int      FlameTextY  = 13;
constexpr double   FlameMinWidth = 0.5;

struct FlameCategory {
	std::string_view key;
	std::string_view label;
	std::string_view color;
	std::string_view about;
};

constexpr std::array<FlameCategory, 10> FlameCategories {{
	{"game", "game threads", "#c084fc", "the title's own threads, and any thread Kyty does not name"},
	{"cp", "command processor", "#818cf8", "Kyty command processor: the thread that runs the guest command buffers"},
	{"execute", "execute", "#38bdf8", "Kyty execute: draws, dispatches and callbacks"},
	{"resolve", "resolve", "#2dd4bf", "Kyty resolve"},
	{"record", "record", "#4ade80", "Kyty record: replays the recorded commands into Vulkan"},
	{"submit", "submit", "#a3e635", "Kyty submit: hands command buffers to the GPU queue"},
	{"mirror", "mirror", "#f472b6", "Kyty guest memory mirror"},
	{"wait", "GPU waits, labels, readbacks", "#fbbf24", "waiting on the GPU, a label or a readback"},
	{"compile", "compiles", "#ef4444", "shader translation or pipeline compile: the stutter to hunt"},
	{"idle", "idle, other", "#3f3f46", "idle or unclassified: not a cost"},
}};

constexpr std::array<std::pair<std::string_view, std::string_view>, 8> RootCategories {{
	{"other", "game"},
	{"guest", "cp"},
	{"execute", "execute"},
	{"resolve", "resolve"},
	{"record", "record"},
	{"submit_ahead", "submit"},
	{"mirror", "mirror"},
	{"compile", "compile"},
}};

constexpr std::array<std::pair<std::string_view, std::string_view>, 18> StageCategories {{
	{"idle", "idle"},
	{"other", "idle"},
	{"compile_wait", "compile"},
	{"wait_gpu", "wait"},
	{"wait_ops", "wait"},
	{"wait_copies", "wait"},
	{"wait_mirror", "wait"},
	{"wait_label", "wait"},
	{"wait_flip", "wait"},
	{"readback", "wait"},
	{"label", "wait"},
	{"submit", "submit"},
	{"vk_submit", "submit"},
	{"queue_lock", "submit"},
	{"resolve", "resolve"},
	{"parse", "resolve"},
	{"replay", "record"},
	{"mirror", "mirror"},
}};

constexpr std::array<uint32_t, 23> NarrowCodes {0x20u, 0x21u, 0x27u, 0x28u, 0x29u, 0x2cu, 0x2du, 0x2eu, 0x2fu, 0x3au, 0x3bu, 0x49u, 0x5bu, 0x5du, 0x66u, 0x69u, 0x6au, 0x6cu, 0x72u, 0x74u, 0x7cu, 0xb7u, 0x203au};
constexpr std::array<uint32_t, 11>  WideCodes {0x25u, 0x2bu, 0x3cu, 0x3eu, 0x40u, 0x4du, 0x57u, 0x6du, 0x77u, 0xd7u, 0x2026u};
constexpr std::array<uint32_t, 23> UpperCodes {0x41u, 0x42u, 0x43u, 0x44u, 0x45u, 0x46u, 0x47u, 0x48u, 0x4au, 0x4bu, 0x4cu, 0x4eu, 0x4fu, 0x50u, 0x51u, 0x52u, 0x53u, 0x54u, 0x55u, 0x56u, 0x58u, 0x59u, 0x5au};

constexpr std::string_view FlameRootName   = "all threads";
constexpr std::string_view FlameRootColor  = "#27272f";
constexpr std::string_view FlameRootAbout  = "every thread kind; threads run in parallel, so the rows add up to more than the frame";
constexpr std::string_view FlameBackground = "#0d0e12";
constexpr std::string_view FlameHint       = "Click a box to zoom \xc2\xb7 Esc resets \xc2\xb7 / searches";
constexpr std::string_view FlameSeparator  = " \xc2\xb7 ";
constexpr std::string_view FlameEllipsis   = "\xe2\x80\xa6";
constexpr std::string_view FlameCss        = "text{font-family:Inter,'Segoe UI','Helvetica Neue',Arial,'Noto Sans','DejaVu Sans',sans-serif;font-size:12px;fill:#f4f4f5}.title{font-size:18px;font-weight:600}.stats{font-size:13px;fill:#a1a1aa}.key text,#status{fill:#a1a1aa}.n{cursor:pointer}.n text{fill:#0d0e12;pointer-events:none}.n.q text{fill:#a1a1aa}.n.r text{fill:#f4f4f5}.n.dim{opacity:.28}.n.hit rect{stroke:#f4f4f5;stroke-width:2}.btn{cursor:pointer}.btn rect{fill:#18181f;stroke:#3f3f46}.btn:hover rect{stroke:#818cf8}.btn text{pointer-events:none}#tip rect{fill:#18181f;stroke:#3f3f46}#tip .b{font-weight:600}#tip .m{fill:#a1a1aa}";
constexpr std::string_view FlameInputStyle = "width:240px;height:26px;box-sizing:border-box;background:#18181f;color:#f4f4f5;border:1px solid #3f3f46;border-radius:6px;padding:0 8px;font:13px Inter,'Segoe UI',Arial,sans-serif;outline:none";
constexpr std::string_view FlameScript =
	R"KYTYJS((function () {
var svg = document.documentElement;
var NS = 'http://www.w3.org/2000/svg';
var frames = Number(svg.getAttribute('data-frames')) || 1;
var wall = Number(svg.getAttribute('data-wall-ms')) || 0;
var pad = Number(svg.getAttribute('data-pad')) || 0;
var width = Number(svg.getAttribute('width'));
var height = Number(svg.getAttribute('height'));
var list = [], byId = {}, root = null, focus = null, hide = false, query = null;
var groups = svg.querySelectorAll('g.n');
var i, n;
for (i = 0; i < groups.length; i++) {
  var g = groups[i];
  n = {g: g, r: g.getElementsByTagName('rect')[0], t: g.getElementsByTagName('text')[0],
    name: g.getAttribute('data-n'), v: Number(g.getAttribute('data-v')), c: g.getAttribute('data-c'),
    ms: g.getAttribute('data-ms'), pct: g.getAttribute('data-pct'), tot: g.getAttribute('data-tot'),
    kids: [], parent: null, idle: 0, hit: false, x: 0, w: 0, on: false};
  byId[g.id] = n;
  list.push(n);
  var p = g.getAttribute('data-p');
  if (p && byId[p]) { n.parent = byId[p]; n.parent.kids.push(n); } else if (!root) { root = n; }
}
if (!root) return;
focus = root;
for (i = list.length - 1; i >= 0; i--) {
  n = list[i];
  if (n.name === 'idle' && n !== root) n.idle = n.v;
  if (n.parent) n.parent.idle += n.idle;
}
var about = {};
var keys = svg.querySelectorAll('g.key');
for (i = 0; i < keys.length; i++) about[keys[i].getAttribute('data-c')] = keys[i].getAttribute('data-d');
about.all = svg.getAttribute('data-all');
function legend() {
  var rows = {};
  for (var k = 0; k < keys.length; k++) {
    var chip = keys[k].getElementsByTagName('rect')[0], label = keys[k].getElementsByTagName('text')[0];
    var y = chip.getAttribute('y'), x = y in rows ? rows[y] : pad;
    chip.setAttribute('x', x.toFixed(1));
    label.setAttribute('x', (x + 16).toFixed(1));
    rows[y] = x + 16 + label.getComputedTextLength() + 18;
  }
}
var probe = document.createElementNS(NS, 'text');
probe.setAttribute('x', '-9999');
probe.setAttribute('y', '-9999');
svg.appendChild(probe);
var sizes = {};
function textWidth(s) {
  var w = 0;
  for (var k = 0; k < s.length; k++) {
    var c = s.charAt(k);
    if (!(c in sizes)) {
      probe.textContent = 'x' + c + 'x';
      var both = probe.getComputedTextLength();
      probe.textContent = 'xx';
      sizes[c] = both - probe.getComputedTextLength();
    }
    w += sizes[c];
  }
  return w;
}
function msText(v) { return v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2); }
function value(m) { return hide ? m.v - m.idle : m.v; }
function numbers(m) {
  if (!hide || m.idle === 0) return [m.ms, m.pct, m.tot];
  var v = value(m);
  return [msText(v / 1000 / frames), (wall > 0 ? 100 * v / 1000 / wall : 0).toFixed(1), (v / 1000).toFixed(1)];
}
function tiers(m) {
  var f = numbers(m), out = [];
  if (m === root) return [m.name + ' · ' + f[0] + ' ms/frame', m.name];
  out.push(m.name + ' · ' + f[0] + ' ms/frame · ' + f[1] + ' %');
  out.push(m.name + ' · ' + f[0] + ' ms/frame');
  out.push(m.name);
  var words = m.name.split('_');
  for (var k = words.length - 1; k >= 1; k--) out.push(words.slice(0, k).join('_') + '…');
  return out;
}
function fit(m, room) {
  var options = tiers(m);
  for (var k = 0; k < options.length; k++) if (textWidth(options[k]) <= room) return options[k];
  return '';
}
function spread(m) {
  var total = value(m);
  if (total <= 0) return;
  var x = m.x;
  for (var k = 0; k < m.kids.length; k++) {
    var c = m.kids[k], v = value(c);
    if (v <= 0) continue;
    c.x = x;
    c.w = m.w * v / total;
    c.on = true;
    x += c.w;
    spread(c);
  }
}
function paint(m) {
  if (!m.on || m.w < 0.5) { m.g.setAttribute('display', 'none'); return; }
  m.g.removeAttribute('display');
  var gap = m.w > 3 ? 1 : 0;
  m.r.setAttribute('x', m.x.toFixed(2));
  m.r.setAttribute('width', (m.w - gap).toFixed(2));
  m.t.setAttribute('x', (m.x + 5).toFixed(2));
  m.t.textContent = fit(m, m.w - 10);
}
function layout() {
  var k, a;
  for (k = 0; k < list.length; k++) list[k].on = false;
  for (a = focus; a; a = a.parent) { a.x = pad; a.w = width - 2 * pad; a.on = true; }
  spread(focus);
  for (k = 0; k < list.length; k++) paint(list[k]);
}
function path(m) {
  var parts = [];
  for (var a = m; a && a !== root; a = a.parent) parts.unshift(a.name);
  return parts.length ? parts.join(' › ') : root.name;
)KYTYJS"
	R"KYTYJS(}
var box = document.getElementById('q');
var status = document.getElementById('status');
var hint = status ? status.textContent : '';
function pattern(q) {
  try { return new RegExp(q, 'i'); } catch (e) { return new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'i'); }
}
function search() {
  var q = box ? box.value.replace(/^\s+|\s+$/g, '') : '';
  query = q ? pattern(q) : null;
  var count = 0, sum = 0, k;
  for (k = 0; k < list.length; k++) {
    n = list[k];
    n.hit = !!query && n !== root && value(n) > 0 && query.test(n.name);
    if (n.hit) count++;
    n.g.classList.toggle('hit', n.hit);
    n.g.classList.toggle('dim', !!query && !n.hit);
  }
  (function top(m, under) {
    if (m.hit && !under) sum += value(m);
    for (var j = 0; j < m.kids.length; j++) top(m.kids[j], under || m.hit);
  })(root, false);
  if (!status) return;
  if (query) {
    status.textContent = count ? count + (count > 1 ? ' boxes match' : ' box matches') + ' · ' + msText(sum / 1000 / frames) +
      ' ms/frame · ' + (wall > 0 ? 100 * sum / 1000 / wall : 0).toFixed(1) + ' % of the frame' : 'no match';
  } else if (focus !== root) {
    status.textContent = 'zoomed on ' + path(focus) + ' · click the bottom row or Esc to reset';
  } else {
    status.textContent = hint;
  }
}
var tip = document.getElementById('tip');
var tipBox = tip.getElementsByTagName('rect')[0];
var tipLines = tip.getElementsByTagName('text');
function point(evt) {
  var m = svg.getScreenCTM(), pt = svg.createSVGPoint();
  pt.x = evt.clientX;
  pt.y = evt.clientY;
  return m ? pt.matrixTransform(m.inverse()) : pt;
}
function show(m, evt) {
  var f = numbers(m);
  var lines = [path(m),
    m === root ? f[0] + ' ms/frame, summed over threads that run in parallel' : f[0] + ' ms/frame · ' + f[1] + ' % of the frame',
    'run total ' + f[2] + ' ms over ' + frames + ' frames' + (hide && m.idle ? ', idle hidden' : ''),
    about[m.c] || ''];
  tip.setAttribute('visibility', 'visible');
  var widest = 0;
  for (var k = 0; k < tipLines.length; k++) {
    tipLines[k].textContent = lines[k] || '';
    widest = Math.max(widest, tipLines[k].getComputedTextLength());
  }
  var w = widest + 20, h = 18 * tipLines.length + 12;
  tipBox.setAttribute('width', w.toFixed(1));
  tipBox.setAttribute('height', h);
  var pt = point(evt), x = pt.x + 14, y = pt.y + 18;
  if (x + w > width - 4) x = Math.max(4, pt.x - w - 10);
  if (y + h > height - 4) y = Math.max(4, pt.y - h - 10);
  tip.setAttribute('transform', 'translate(' + x.toFixed(1) + ',' + y.toFixed(1) + ')');
}
function hideTip() { tip.setAttribute('visibility', 'hidden'); }
function owner(target) {
  while (target && target !== svg) {
    if (target.classList && target.classList.contains('n')) return target;
    target = target.parentNode;
  }
  return null;
}
function zoom(m) {
  focus = m && value(m) > 0 ? m : root;
  layout();
  search();
}
var flame = document.getElementById('flame');
flame.addEventListener('mousemove', function (evt) {
  var g = owner(evt.target);
  if (g) show(byId[g.id], evt); else hideTip();
});
flame.addEventListener('mouseleave', hideTip);
flame.addEventListener('click', function (evt) {
  var g = owner(evt.target);
  if (g) { hideTip(); zoom(byId[g.id]); }
});
function on(id, fn) { var el = document.getElementById(id); if (el) el.addEventListener('click', fn); }
on('reset', function () { zoom(root); });
on('idle', function () {
  hide = !hide;
  var label = document.getElementById('idle').getElementsByTagName('text')[0];
  label.textContent = hide ? 'Show idle' : 'Hide idle';
  zoom(focus);
});
document.addEventListener('keydown', function (evt) {
  if (evt.key === 'Escape') {
    if (box) { box.value = ''; box.blur(); }
    zoom(root);
  } else if (evt.key === '/' && box && evt.target !== box) {
    evt.preventDefault();
    box.focus();
  }
});
if (box) box.addEventListener('input', search);
function fitWidth() {
  var w = Math.max(640, Math.floor(window.innerWidth || width));
  if (w === width) return;
  width = w;
  svg.setAttribute('width', w);
  svg.setAttribute('viewBox', '0 0 ' + w + ' ' + height);
  layout();
  search();
}
window.addEventListener('resize', fitWidth);
legend();
layout();
search();
fitWidth();
})();
)KYTYJS";

std::string Escape(std::string_view text) {
	std::string out;
	out.reserve(text.size());
	for (const char c: text) {
		if (c == '&') {
			out += "&amp;";
		} else if (c == '<') {
			out += "&lt;";
		} else if (c == '>') {
			out += "&gt;";
		} else {
			out += c;
		}
	}
	return out;
}

std::string Attribute(std::string_view text) {
	std::string out = Escape(text);
	std::string quoted;
	quoted.reserve(out.size() + 2);
	quoted += '"';
	for (const char c: out) {
		if (c == '"') {
			quoted += "&quot;";
		} else {
			quoted += c;
		}
	}
	quoted += '"';
	return quoted;
}

template <size_t N>
bool Holds(const std::array<uint32_t, N>& codes, uint32_t code) {
	return std::ranges::binary_search(codes, code);
}

double Estimate(std::string_view text, double size = 12.0) {
	double total = 0;
	for (size_t at = 0; at < text.size();) {
		const auto lead   = static_cast<unsigned char>(text[at]);
		uint32_t   code   = lead;
		size_t     length = 1;
		if (lead >= 0xf0u) {
			length = 4;
			code   = lead & 0x07u;
		} else if (lead >= 0xe0u) {
			length = 3;
			code   = lead & 0x0fu;
		} else if (lead >= 0xc0u) {
			length = 2;
			code   = lead & 0x1fu;
		}
		for (size_t index = 1; index < length && at + index < text.size(); ++index) {
			code = (code << 6u) | (static_cast<unsigned char>(text[at + index]) & 0x3fu);
		}
		at += length;
		if (Holds(NarrowCodes, code)) {
			total += 0.47;
		} else if (Holds(WideCodes, code)) {
			total += 1.0;
		} else if (Holds(UpperCodes, code)) {
			total += 0.8;
		} else {
			total += 0.66;
		}
	}
	return total * size;
}

std::string_view Lookup(const auto& table, std::string_view name, std::string_view fallback) {
	for (const auto& [key, value]: table) {
		if (key == name) return value;
	}
	return fallback;
}

std::string_view CategoryOf(std::string_view name, size_t depth, std::string_view parent) {
	if (depth == 0) return "all";
	if (depth == 1) return Lookup(RootCategories, name, "idle");
	return Lookup(StageCategories, name, parent);
}

std::string_view ColorOf(std::string_view category) {
	for (const auto& entry: FlameCategories) {
		if (entry.key == category) return entry.color;
	}
	return FlameRootColor;
}

std::string MsText(double value) {
	if (value >= 100) return fmt::format("{:.0f}", value);
	if (value >= 10) return fmt::format("{:.1f}", value);
	return fmt::format("{:.2f}", value);
}

std::vector<std::string> Tiers(std::string_view name, std::string_view per_frame, std::string_view share, bool root) {
	if (root) return {fmt::format("{}{}{} ms/frame", name, FlameSeparator, per_frame), std::string(name)};
	std::vector<std::string> out {fmt::format("{0}{1}{2} ms/frame{1}{3} %", name, FlameSeparator, per_frame, share),
	                              fmt::format("{}{}{} ms/frame", name, FlameSeparator, per_frame), std::string(name)};
	std::vector<std::string_view> words;
	size_t                        begin = 0;
	while (true) {
		const auto end = name.find('_', begin);
		words.push_back(name.substr(begin, end == std::string_view::npos ? std::string_view::npos : end - begin));
		if (end == std::string_view::npos) break;
		begin = end + 1;
	}
	for (size_t count = words.size() - 1; count >= 1; --count) {
		std::string head;
		for (size_t index = 0; index < count; ++index) {
			if (index != 0) head += '_';
			head += words[index];
		}
		out.push_back(head + std::string(FlameEllipsis));
	}
	return out;
}

std::string Fit(const std::vector<std::string>& options, double room) {
	for (const auto& option: options) {
		if (Estimate(option) <= room) return option;
	}
	return {};
}

struct FlameNode {
	std::string                      name;
	uint64_t                         value = 0;
	std::map<std::string, FlameNode> children;
	std::vector<const FlameNode*>    kids;
	const FlameNode*                 parent = nullptr;
	size_t                           depth  = 0;
	std::string_view                 category;
	double                           x = 0;
	double                           w = 0;
};

void Finish(FlameNode& node) {
	node.category = CategoryOf(node.name, node.depth, node.parent != nullptr ? node.parent->category : std::string_view("all"));
	std::vector<FlameNode*> busy;
	std::vector<FlameNode*> idle;
	for (auto& [name, child]: node.children) {
		child.parent = &node;
		child.depth  = node.depth + 1;
		(name == "idle" ? idle : busy).push_back(&child);
	}
	std::ranges::stable_sort(busy, [](const FlameNode* a, const FlameNode* b) { return a->value > b->value; });
	node.kids.clear();
	for (auto* child: busy) node.kids.push_back(child);
	for (auto* child: idle) node.kids.push_back(child);
	for (auto* child: busy) Finish(*child);
	for (auto* child: idle) Finish(*child);
}

size_t Depth(const FlameNode& node) {
	size_t deepest = 0;
	for (const auto* child: node.kids) deepest = std::max(deepest, Depth(*child));
	return 1 + deepest;
}

void Spread(FlameNode& node, double x, double w) {
	node.x = x;
	node.w = w;
	if (node.value == 0) return;
	double offset = x;
	for (const auto* kid: node.kids) {
		auto&        child = const_cast<FlameNode&>(*kid);
		const double width = w * static_cast<double>(child.value) / static_cast<double>(node.value);
		Spread(child, offset, width);
		offset += width;
	}
}

std::string Stats(const FlameHeader& header) {
	std::string frames = fmt::format("{} frames", header.frames);
	if (header.open_frames != 0) frames += fmt::format(" (+{} not presented)", header.open_frames);
	const auto fps = header.seconds > 0 ? std::optional<double>(static_cast<double>(header.frames) / header.seconds) : std::nullopt;
	const std::string parts[] = {
	    frames,
	    "median " + (header.median_ms ? fmt::format("{:.1f} ms", *header.median_ms) : std::string("n/a")),
	    "p90 " + (header.p90_ms ? fmt::format("{:.1f} ms", *header.p90_ms) : std::string("n/a")),
	    fps ? fmt::format("{:.1f} fps", *fps) : std::string("n/a fps"),
	    fmt::format("run {:.1f} s", header.seconds),
	    "GPU busy " + (header.gpu_busy ? fmt::format("{:.1f} %", 100.0 * *header.gpu_busy) : std::string("n/a")),
	};
	std::string out;
	for (const auto& part: parts) {
		if (!out.empty()) out += FlameSeparator;
		out += part;
	}
	return out;
}

struct LegendKey {
	double              x = 0;
	const FlameCategory* category = nullptr;
};

std::vector<std::vector<LegendKey>> LegendRows() {
	std::vector<std::vector<LegendKey>> rows(1);
	double                              x = FlamePad;
	for (const auto& category: FlameCategories) {
		const double advance = 16 + Estimate(category.label) + 16;
		if (!rows.back().empty() && x + advance - 16 > FlameWidth - FlamePad) {
			rows.emplace_back();
			x = FlamePad;
		}
		rows.back().push_back({x, &category});
		x += advance;
	}
	return rows;
}

double Percentile(std::vector<float> values, double share) {
	if (values.empty()) return 0;
	std::ranges::sort(values);
	const double rank = share * static_cast<double>(values.size() - 1);
	const auto   low  = static_cast<size_t>(std::floor(rank));
	const auto   high = std::min(low + 1, values.size() - 1);
	return static_cast<double>(values[low]) + (static_cast<double>(values[high]) - static_cast<double>(values[low])) * (rank - static_cast<double>(low));
}

double Mean(const std::vector<float>& values) {
	if (values.empty()) return 0;
	double sum = 0;
	for (const float value: values) sum += static_cast<double>(value);
	return sum / static_cast<double>(values.size());
}

bool Matches(std::string_view name) {
	const auto digit = [&](size_t at) { return at < name.size() && name[at] >= '0' && name[at] <= '9'; };
	constexpr std::string_view shape = "dddd-dd-dd_dd-dd-dd";
	if (name.size() < shape.size()) return false;
	for (size_t index = 0; index < shape.size(); ++index) {
		if (shape[index] == 'd' ? !digit(index) : name[index] != shape[index]) return false;
	}
	if (name.size() == shape.size()) return true;
	if (name[shape.size()] != '-' || name.size() == shape.size() + 1) return false;
	for (size_t index = shape.size() + 1; index < name.size(); ++index) {
		if (!digit(index)) return false;
	}
	return true;
}

uint64_t FolderBytes(const std::filesystem::path& folder) {
	uint64_t         bytes = 0;
	std::error_code  error;
	for (std::filesystem::recursive_directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
		std::error_code size_error;
		if (it->is_regular_file(size_error)) {
			const auto size = it->file_size(size_error);
			if (!size_error) bytes += size;
		}
	}
	return bytes;
}

bool Live(const std::filesystem::path& folder) {
	std::error_code error;
	const auto      stamp = std::filesystem::last_write_time(folder / "frames.jsonl", error);
	if (error) return false;
	const auto age = std::chrono::duration_cast<std::chrono::seconds>(std::filesystem::file_time_type::clock::now() - stamp);
	return age.count() < static_cast<int64_t>(LiveSeconds);
}

std::string PathUtf8(const std::filesystem::path& path) {
	const auto utf8 = path.u8string();
	return std::string(reinterpret_cast<const char*>(utf8.data()), utf8.size());
}

bool WriteAtomic(const std::filesystem::path& path, const std::string& text) {
	auto temporary = path;
	temporary += ".tmp";
#if defined(_WIN32)
	std::FILE* file = _wfopen(temporary.c_str(), L"wb");
#else
	std::FILE* file = std::fopen(temporary.c_str(), "wb");
#endif
	if (file == nullptr) return false;
	const bool written = std::fwrite(text.data(), 1, text.size(), file) == text.size();
	const bool closed  = std::fclose(file) == 0;
	std::error_code error;
	if (!written || !closed) {
		std::filesystem::remove(temporary, error);
		return false;
	}
	std::filesystem::rename(temporary, path, error);
	if (error) {
		std::filesystem::remove(temporary, error);
		return false;
	}
	return true;
}

}

std::string FlameSvg(const std::map<std::string, uint64_t>& stacks_us, const FlameHeader& header) {
	FlameNode root;
	root.name = FlameRootName;
	for (const auto& [path, value]: stacks_us) {
		if (value == 0) continue;
		FlameNode* node = &root;
		node->value += value;
		size_t begin = 0;
		while (begin <= path.size()) {
			auto end = path.find(';', begin);
			if (end == std::string::npos) end = path.size();
			const auto part  = path.substr(begin, end - begin);
			auto&      child = node->children[part];
			child.name       = part;
			child.value += value;
			node = &child;
			begin = end + 1;
		}
	}
	Finish(root);
	Spread(root, FlamePad, FlameWidth - 2 * FlamePad);
	const auto   depth        = static_cast<int>(Depth(root));
	const auto   rows         = LegendRows();
	constexpr int legend_top  = 66;
	const int    controls_top = legend_top + 18 * (static_cast<int>(rows.size()) - 1) + 24;
	const int    flame_top    = controls_top + 26 + 14;
	const int    height       = flame_top + depth * FlameRow + FlamePad;
	const auto   counted      = std::max<uint64_t>(header.frames + header.open_frames, 1);
	std::string  out;
	out.reserve(size_t {1} << 16u);
	const auto line = [&](std::string_view text) {
		out += text;
		out += '\n';
	};
	line("<?xml version=\"1.0\" encoding=\"UTF-8\"?>");
	line(fmt::format("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{0}\" height=\"{1}\" viewBox=\"0 0 {0} {1}\" "
	                 "data-frames=\"{2}\" data-wall-ms=\"{3:.3f}\" data-pad=\"{4}\" data-all={5}>",
	                 FlameWidth, height, counted, header.wall_ms, FlamePad, Attribute(FlameRootAbout)));
	line(fmt::format("<style>{}</style>", FlameCss));
	line(fmt::format("<rect id=\"bg\" width=\"100%\" height=\"100%\" fill=\"{}\"/>", FlameBackground));
	line(fmt::format("<text class=\"title\" x=\"{}\" y=\"30\">{}</text>", FlamePad, Escape(header.run)));
	line(fmt::format("<text class=\"stats\" x=\"{}\" y=\"52\">{}</text>", FlamePad, Escape(Stats(header))));
	line("<g id=\"legend\">");
	for (size_t index = 0; index < rows.size(); ++index) {
		const int y = legend_top + 18 * static_cast<int>(index);
		for (const auto& key: rows[index]) {
			line(fmt::format("<g class=\"key\" data-c=\"{}\" data-d={}><rect x=\"{:.1f}\" y=\"{}\" width=\"10\" height=\"10\" rx=\"2\" "
			                 "fill=\"{}\"/><text x=\"{:.1f}\" y=\"{}\">{}</text></g>",
			                 key.category->key, Attribute(key.category->about), key.x, y, key.category->color, key.x + 16, y + 9,
			                 Escape(key.category->label)));
		}
	}
	line("</g>");
	const int idle_x  = FlamePad + 252;
	const int reset_x = idle_x + 92;
	line(fmt::format("<foreignObject x=\"{}\" y=\"{}\" width=\"240\" height=\"26\"><input xmlns=\"http://www.w3.org/1999/xhtml\" "
	                 "id=\"q\" type=\"search\" placeholder=\"Search stages (regex)\" autocomplete=\"off\" spellcheck=\"false\" "
	                 "style=\"{}\"/></foreignObject>",
	                 FlamePad, controls_top, FlameInputStyle));
	line(fmt::format("<g class=\"btn\" id=\"idle\"><rect x=\"{}\" y=\"{}\" width=\"84\" height=\"26\" rx=\"6\"/>"
	                 "<text x=\"{}\" y=\"{}\">Hide idle</text></g>",
	                 idle_x, controls_top, idle_x + 12, controls_top + 17));
	line(fmt::format("<g class=\"btn\" id=\"reset\"><rect x=\"{}\" y=\"{}\" width=\"92\" height=\"26\" rx=\"6\"/>"
	                 "<text x=\"{}\" y=\"{}\">Reset zoom</text></g>",
	                 reset_x, controls_top, reset_x + 12, controls_top + 17));
	line(fmt::format("<text id=\"status\" x=\"{}\" y=\"{}\">{}</text>", reset_x + 104, controls_top + 17, Escape(FlameHint)));
	line("<g id=\"flame\">");
	size_t                                       next = 0;
	std::map<const FlameNode*, std::string>      ids;
	const std::function<void(const FlameNode&)> emit = [&](const FlameNode& node) {
		const auto id = fmt::format("n{}", next++);
		ids[&node]    = id;
		const int    y        = flame_top + (depth - 1 - static_cast<int>(node.depth)) * FlameRow;
		const double ms       = static_cast<double>(node.value) / 1000.0;
		const auto   per_frame = MsText(ms / static_cast<double>(counted));
		const auto   share    = fmt::format("{:.1f}", header.wall_ms > 0 ? 100.0 * ms / header.wall_ms : 0.0);
		const auto   total    = fmt::format("{:.1f}", ms);
		const bool   is_root  = node.parent == nullptr;
		const auto   classes  = is_root ? "n r" : (node.category == "idle" ? "n q" : "n");
		const bool   hidden   = node.w < FlameMinWidth;
		const double gap      = node.w > 3 ? 1.0 : 0.0;
		const auto   label    = hidden ? std::string() : Fit(Tiers(node.name, per_frame, share, is_root), node.w - 2 * FlameTextX);
		const auto   parent   = node.parent != nullptr ? fmt::format(" data-p=\"{}\"", ids[node.parent]) : std::string();
		line(fmt::format("<g class=\"{}\" id=\"{}\"{} data-n={} data-c=\"{}\" data-v=\"{}\" data-ms=\"{}\" data-pct=\"{}\" "
		                 "data-tot=\"{}\"{}><rect x=\"{:.2f}\" y=\"{}\" width=\"{:.2f}\" height=\"{}\" rx=\"2\" fill=\"{}\"/>"
		                 "<text x=\"{:.2f}\" y=\"{}\">{}</text></g>",
		                 classes, id, parent, Attribute(node.name), node.category, node.value, per_frame, share, total,
		                 hidden ? " display=\"none\"" : "", node.x, y, node.w - gap, FlameBox, ColorOf(node.category),
		                 node.x + FlameTextX, y + FlameTextY, Escape(label)));
		for (const auto* child: node.kids) emit(*child);
	};
	emit(root);
	line("</g>");
	line("<g id=\"tip\" visibility=\"hidden\" pointer-events=\"none\"><rect width=\"10\" height=\"10\" rx=\"6\"/>"
	     "<text class=\"b\" x=\"10\" y=\"20\"></text><text x=\"10\" y=\"38\"></text><text x=\"10\" y=\"56\"></text>"
	     "<text class=\"m\" x=\"10\" y=\"74\"></text></g>");
	out += "<script><![CDATA[\n";
	out += FlameScript;
	out += "]]></script>\n";
	line("</svg>");
	return out;
}

void Digest::Add(const FrameFacts& frame, bool partial) {
	m_revision++;
	m_first_start = std::min(m_first_start, frame.t - frame.wall_ms / 1000.0);
	m_last_end    = std::max(m_last_end, frame.t);
	if (partial) {
		m_has_pending = true;
		m_pending     = frame;
		m_pending.stacks = nullptr;
		m_pending_stacks.clear();
		if (frame.stacks != nullptr) m_pending_stacks = *frame.stacks;
		return;
	}
	m_has_pending = false;
	m_pending_stacks.clear();
	m_frames++;
	m_wall_ms += frame.wall_ms;
	if (m_wall.size() < MaxSamples) m_wall.push_back(static_cast<float>(frame.wall_ms));
	if (frame.gpu_ms >= 0 && m_gpu.size() < MaxSamples) m_gpu.push_back(static_cast<float>(frame.gpu_ms));
	for (size_t stage = 0; stage < StageCount; ++stage) m_stage_ms[stage] += frame.stage_ms[stage];
	for (size_t counter = 0; counter < CounterCount; ++counter) m_counts[counter] += frame.counts[counter];
	if (frame.stacks != nullptr) {
		for (const auto& [path, ms]: *frame.stacks) m_stacks[path] += ms;
	}
	m_rss_peak  = std::max(m_rss_peak, frame.rss_mib);
	m_vram_peak = std::max(m_vram_peak, frame.vram_mib);
	Worst worst;
	worst.number  = frame.number;
	worst.wall_ms = frame.wall_ms;
	for (size_t stage = 0; stage < StageCount; ++stage) {
		if (static_cast<Stage>(stage) == Stage::Idle) continue;
		if (frame.stage_ms[stage] > worst.stage_ms) {
			worst.stage    = static_cast<Stage>(stage);
			worst.stage_ms = frame.stage_ms[stage];
		}
	}
	if (m_worst.size() < WorstCount) {
		m_worst.push_back(worst);
	} else {
		auto smallest = std::ranges::min_element(m_worst, [](const Worst& a, const Worst& b) { return a.wall_ms < b.wall_ms; });
		if (smallest->wall_ms < worst.wall_ms) *smallest = worst;
	}
}

bool Digest::Empty() const {
	return m_frames == 0 && !m_has_pending;
}

uint64_t Digest::Frames() const {
	return m_frames;
}

uint64_t Digest::Revision() const {
	return m_revision;
}

std::map<std::string, uint64_t> Digest::Stacks() const {
	std::map<std::string, double> merged = m_stacks;
	for (const auto& [path, ms]: m_pending_stacks) merged[path] += ms;
	std::map<std::string, uint64_t> out;
	for (const auto& [path, ms]: merged) {
		if (ms > 0) out[path] = std::max<uint64_t>(1, static_cast<uint64_t>(std::llround(ms * 1000.0)));
	}
	return out;
}

FlameHeader Digest::Header(std::string_view run) const {
	FlameHeader header;
	header.run         = run;
	header.frames      = m_frames;
	header.open_frames = m_has_pending ? 1 : 0;
	header.wall_ms     = m_wall_ms + (m_has_pending ? m_pending.wall_ms : 0.0);
	if (!m_wall.empty()) {
		header.median_ms = Percentile(m_wall, 0.5);
		header.p90_ms    = Percentile(m_wall, 0.9);
	}
	header.seconds = m_last_end > m_first_start ? m_last_end - m_first_start : 0.0;
	const double wall_mean = Mean(m_wall);
	if (!m_gpu.empty() && wall_mean > 0) header.gpu_busy = Mean(m_gpu) / wall_mean;
	return header;
}

std::string Digest::Svg(std::string_view run) const {
	return FlameSvg(Stacks(), Header(run));
}

std::string Digest::Folded() const {
	std::string out;
	for (const auto& [path, us]: Stacks()) out += fmt::format("{} {}\n", path, us);
	return out;
}

std::string Digest::Report(std::string_view run) const {
	std::vector<std::string> out;
	const auto count = [&](Counter counter) {
		const auto index = static_cast<size_t>(counter);
		return m_counts[index] + (m_has_pending ? m_pending.counts[index] : 0);
	};
	const auto failures = count(Counter::Skipped) + count(Counter::NullImages);
	if (failures != 0) {
		out.push_back(fmt::format("rendering: failed ({} skipped operations, {} null images); FPS does not demonstrate a rendering improvement",
		                          count(Counter::Skipped), count(Counter::NullImages)));
	} else if (m_frames == 0) {
		out.push_back("rendering: unverified (no presented frame)");
	} else {
		out.push_back("rendering: no skipped operations or null images observed; image correctness is not checked");
	}
	if (const auto unbound = count(Counter::UnboundDraws); unbound != 0) {
		out.push_back(fmt::format("{} draws without a bound framebuffer or pixel shader (not failures: nothing to render)", unbound));
	}
	const double seconds = m_wall_ms / 1000.0;
	out.push_back(fmt::format("frame profile of {}: {} frames in {:.1f} s ({:.1f} fps){}", run, m_frames, seconds,
	                          seconds > 0 ? static_cast<double>(m_frames) / seconds : 0.0,
	                          m_has_pending ? ", plus one frame still open" : ""));
	const double wall_max = m_wall.empty() ? 0.0 : static_cast<double>(*std::ranges::max_element(m_wall));
	out.push_back(fmt::format("wall_ms mean {:.3f} p50 {:.3f} p90 {:.3f} p99 {:.3f} max {:.3f}", Mean(m_wall),
	                          Percentile(m_wall, 0.5), Percentile(m_wall, 0.9), Percentile(m_wall, 0.99), wall_max));
	if (m_gpu.empty()) {
		out.push_back("gpu busy ms: no sampled frame");
	} else {
		out.push_back(fmt::format("gpu busy ms: {} frames, mean {:.3f}, p50 {:.3f}, max {:.3f}", m_gpu.size(), Mean(m_gpu),
		                          Percentile(m_gpu, 0.5), static_cast<double>(*std::ranges::max_element(m_gpu))));
	}
	std::array<double, StageCount> stages = m_stage_ms;
	for (size_t stage = 0; stage < StageCount; ++stage) {
		if (m_has_pending) stages[stage] += m_pending.stage_ms[stage];
	}
	const double wall_total = m_wall_ms + (m_has_pending ? m_pending.wall_ms : 0.0);
	std::vector<std::pair<size_t, double>> order;
	for (size_t stage = 0; stage < StageCount; ++stage) {
		if (stages[stage] >= 0.0005) order.emplace_back(stage, stages[stage]);
	}
	std::ranges::sort(order, [](const auto& a, const auto& b) { return a.second > b.second; });
	out.push_back("stage shares of wall time (flipping thread):");
	for (size_t index = 0; index < std::min<size_t>(order.size(), 12); ++index) {
		out.push_back(fmt::format("  {:<18} {:6.2f} %  {:>12.3f} ms", StageName(static_cast<Stage>(order[index].first)),
		                          wall_total > 0 ? 100.0 * order[index].second / wall_total : 0.0, order[index].second));
	}
	std::vector<std::pair<size_t, double>> waits;
	for (const auto& entry: order) {
		if (IsWait(static_cast<Stage>(entry.first))) waits.push_back(entry);
	}
	if (!waits.empty()) {
		out.push_back("named waits (flipping thread):");
		for (size_t index = 0; index < std::min<size_t>(waits.size(), 6); ++index) {
			out.push_back(fmt::format("  {:<18} {:>12.3f} ms", StageName(static_cast<Stage>(waits[index].first)), waits[index].second));
		}
	}
	std::string counts = "counts:";
	for (const auto counter: {Counter::Draws, Counter::Dispatches, Counter::Submits, Counter::Waits, Counter::GuestSubmits,
	                          Counter::GuestFlips, Counter::Skipped, Counter::NullImages, Counter::UnboundDraws, Counter::Fallbacks, Counter::Compiles}) {
		counts += fmt::format(" {} {},", CounterName(counter), count(counter));
	}
	counts.pop_back();
	out.push_back(counts);
	out.push_back(fmt::format("compiles: {} background, {:.1f} ms in the driver; translations: {}, {:.1f} ms",
	                          count(Counter::Compiles), static_cast<double>(count(Counter::CompileUs)) / 1000.0,
	                          count(Counter::Translations), static_cast<double>(count(Counter::TranslateUs)) / 1000.0));
	const double rss_peak  = std::max(m_rss_peak, m_has_pending ? m_pending.rss_mib : 0.0);
	const double vram_peak = std::max(m_vram_peak, m_has_pending ? m_pending.vram_mib : 0.0);
	out.push_back(fmt::format("memory peaks: rss {:.0f} MiB, vram {:.0f} MiB", rss_peak, vram_peak));
	auto worst = m_worst;
	std::ranges::sort(worst, [](const Worst& a, const Worst& b) { return a.wall_ms > b.wall_ms; });
	out.push_back(fmt::format("worst {} frames:", worst.size()));
	for (const auto& item: worst) {
		out.push_back(fmt::format("  frame {}: {:.3f} ms, mostly {} ({:.3f} ms)", item.number, item.wall_ms, StageName(item.stage), item.stage_ms));
	}
	out.push_back("short report written by the emulator; python3 tools/frame-profile.py <this folder> writes the full one over it");
	std::string text = "```\n";
	for (const auto& line: out) {
		text += line;
		text += '\n';
	}
	return text + "```\n";
}

bool Digest::Write(const std::filesystem::path& directory) const {
	if (Empty()) return false;
	const auto run = PathUtf8(directory.filename());
	bool       ok  = WriteAtomic(directory / "flame.svg", Svg(run));
	ok             = WriteAtomic(directory / "frames.folded", Folded()) && ok;
	ok             = WriteAtomic(directory / "report.md", Report(run)) && ok;
	return ok;
}

Target ParseTarget(const char* value) {
	Target target;
	if (value == nullptr) return target;
	std::string text(value);
	const auto  first = text.find_first_not_of(" \t");
	if (first == std::string::npos) return target;
	text = text.substr(first, text.find_last_not_of(" \t") - first + 1);
	std::string lower = text;
	for (auto& c: lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	if (lower == "0" || lower == "off" || lower == "false" || lower == "no" || lower == "none") {
		target.on = false;
		return target;
	}
	if (lower == "1" || lower == "on" || lower == "true" || lower == "yes" || lower == "auto") return target;
	target.automatic = false;
	target.folder    = text;
	return target;
}

std::filesystem::path NewRunFolder(const std::filesystem::path& root, std::time_t now) {
	std::tm local {};
#ifdef _WIN32
	localtime_s(&local, &now);
#else
	localtime_r(&now, &local);
#endif
	char stamp[32] {};
	std::strftime(stamp, sizeof(stamp), "%Y-%m-%d_%H-%M-%S", &local);
	std::error_code error;
	std::filesystem::create_directories(root, error);
	for (int attempt = 1; attempt < 100; ++attempt) {
		const auto folder = root / (attempt == 1 ? std::string(stamp) : fmt::format("{}-{}", stamp, attempt));
		std::error_code created_error;
		if (std::filesystem::create_directory(folder, created_error)) return folder;
		if (created_error) break;
	}
	return {};
}

size_t PruneRuns(const std::filesystem::path& root, uint32_t keep, uint64_t max_bytes) {
	if (keep == UINT32_MAX && max_bytes == 0) return 0;
	std::vector<std::filesystem::path> runs;
	std::error_code                    error;
	for (std::filesystem::directory_iterator it(root, error), end; !error && it != end; it.increment(error)) {
		std::error_code kind_error;
		if (it->is_directory(kind_error) && Matches(PathUtf8(it->path().filename()))) runs.push_back(it->path());
	}
	std::ranges::sort(runs, [](const auto& a, const auto& b) { return PathUtf8(a.filename()) > PathUtf8(b.filename()); });
	size_t removed = 0;
	const auto drop = [&](const std::filesystem::path& folder) {
		if (Live(folder)) return false;
		std::error_code remove_error;
		std::filesystem::remove_all(folder, remove_error);
		if (remove_error) return false;
		removed++;
		return true;
	};
	std::vector<std::filesystem::path> kept;
	for (size_t index = 0; index < runs.size(); ++index) {
		if (index >= keep && drop(runs[index])) continue;
		kept.push_back(runs[index]);
	}
	if (max_bytes != 0) {
		uint64_t total = 0;
		std::vector<uint64_t> sizes;
		for (const auto& folder: kept) {
			sizes.push_back(FolderBytes(folder));
			total += sizes.back();
		}
		for (size_t index = kept.size(); index-- > 0 && total > max_bytes;) {
			if (drop(kept[index])) total -= sizes[index];
		}
	}
	return removed;
}

}
