#include "graphics/host_gpu/renderer/renderTarget.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace {

using Libs::Graphics::ClampRenderAreaToImageView;
using Libs::Graphics::IntersectRenderAreas;

constexpr const char* Name = "kyty_shim_render_area_clamp";

int g_failures = 0;

void Check(bool ok, const std::string& what) {
	if (ok) return;
	if (g_failures++ < 16) {
		std::fprintf(stderr, "%s: FAILED: %s\n", Name, what.c_str());
	}
}

void TestNativeDepthAndGuestExtents() {
	const auto depth_view = ClampRenderAreaToImageView({1448u, 900u}, {1440u, 900u, 1u}, 0u);
	Check(depth_view.width == 1440u && depth_view.height == 900u,
	      "render area was not clamped to native depth backing extent");

	const auto guest_view = ClampRenderAreaToImageView({1440u, 900u}, {1448u, 900u, 1u}, 0u);
	Check(guest_view.width == 1440u && guest_view.height == 900u,
	      "larger cached backing expanded the guest target extent");

	const auto zero_area = ClampRenderAreaToImageView({0u, 900u}, {1440u, 900u, 1u}, 0u);
	Check(zero_area.width == 0u && zero_area.height == 900u,
	      "zero render area component was altered");
}

void TestOrderInvarianceAndMultiMrt() {
	const auto small_then_large = IntersectRenderAreas({1440u, 900u}, {1448u, 900u});
	Check(small_then_large.width == 1440u && small_then_large.height == 900u,
	      "larger later attachment expanded render area");

	const auto large_then_small = IntersectRenderAreas({1448u, 900u}, {1440u, 900u});
	Check(large_then_small.width == 1440u && large_then_small.height == 900u,
	      "smaller later attachment failed to constrain render area");
	Check(small_then_large == large_then_small,
	      "render area intersection depended on attachment order");

	const std::array<vk::Extent2D, 4> targets = {{
	    ClampRenderAreaToImageView({1920u, 1080u}, {1920u, 1080u, 1u}, 0u),
	    ClampRenderAreaToImageView({1920u, 1080u}, {1920u, 1080u, 1u}, 1u),
	    ClampRenderAreaToImageView({1280u, 720u}, {2560u, 1440u, 1u}, 0u),
	    ClampRenderAreaToImageView({1448u, 600u}, {1440u, 600u, 1u}, 0u),
	}};

	vk::Extent2D forward{std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max()};
	for (const auto& t : targets) {
		forward = IntersectRenderAreas(forward, t);
	}
	vk::Extent2D reverse{std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max()};
	for (size_t i = targets.size(); i-- > 0;) {
		reverse = IntersectRenderAreas(reverse, targets[i]);
	}
	Check(forward.width == 960u && forward.height == 540u,
	      "multi-MRT plus depth intersection yielded unexpected extent");
	Check(forward == reverse, "multi-MRT intersection was not order-invariant");
}

void TestMipExtents() {
	const auto mip_1 = ClampRenderAreaToImageView({2880u, 1800u}, {2880u, 1800u, 1u}, 1u);
	Check(mip_1.width == 1440u && mip_1.height == 900u,
	      "render area did not clamp to mip level 1 extent");

	const auto mip_3 = ClampRenderAreaToImageView({1920u, 1080u}, {1920u, 1080u, 1u}, 3u);
	Check(mip_3.width == 240u && mip_3.height == 135u,
	      "render area did not clamp to mip level 3 extent");

	const auto asymmetric = ClampRenderAreaToImageView({1024u, 64u}, {1024u, 2u, 1u}, 3u);
	Check(asymmetric.width == 128u && asymmetric.height == 1u,
	      "asymmetric mip dimension did not clamp to 1 on the short axis");

	const auto tiny_mip = ClampRenderAreaToImageView({1448u, 900u}, {1u, 2u, 1u}, 5u);
	Check(tiny_mip.width == 1u && tiny_mip.height == 1u,
	      "tiny mip extent fell below minimum 1x1 dimension");

	const auto huge_mip = ClampRenderAreaToImageView({64u, 64u}, {16u, 16u, 1u}, 32u);
	Check(huge_mip.width == 1u && huge_mip.height == 1u,
	      "large mip level count did not terminate cleanly at 1x1");
}

}

int main() {
	TestNativeDepthAndGuestExtents();
	TestOrderInvarianceAndMultiMrt();
	TestMipExtents();
	if (g_failures != 0) {
		return 1;
	}
	std::printf("%s: ok\n", Name);
	return 0;
}
