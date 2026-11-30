#include <string_view>

extern "C" int RunKytyCrossQueueLabelOrderTest(bool buffer_write_coverage);
extern "C" int RunKytyRendererShutdownTest();
extern "C" int RunKytyCpuKickTest();
extern "C" int RunKytyGuestCpuReadTest();
extern "C" int RunKytyGpuOrderedReleaseMemTest();

int main(int argc, char** argv) {
	if (argc == 2 && std::string_view(argv[1]) == "gpu-ordered-release-mem") {
		return RunKytyGpuOrderedReleaseMemTest();
	}
	if (argc == 2 && std::string_view(argv[1]) == "guest-cpu-read") {
		return RunKytyGuestCpuReadTest();
	}
	if (argc == 2 && std::string_view(argv[1]) == "cpu-kick") {
		return RunKytyCpuKickTest();
	}
	if (argc == 2 && std::string_view(argv[1]) == "renderer-shutdown") {
		return RunKytyRendererShutdownTest();
	}
	return RunKytyCrossQueueLabelOrderTest(argc == 2 && std::string_view(argv[1]) == "buffer-write-coverage");
}
