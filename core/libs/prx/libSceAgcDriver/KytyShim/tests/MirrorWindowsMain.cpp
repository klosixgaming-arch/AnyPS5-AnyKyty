#include <string_view>

extern "C" int RunKytyMirrorWindowsTest(bool sparse_import_only);

int main(int argc, char** argv) {
	if (argc == 1) return RunKytyMirrorWindowsTest(false);
	if (argc == 2 && std::string_view(argv[1]) == "sparse-import") return RunKytyMirrorWindowsTest(true);
	return 2;
}
