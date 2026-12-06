#include "prx/libSceFios2/include/Api.hpp"
#include "Runtime.hpp"
#include "SceTypes.hpp"
#include "prx/libc/include/General.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

namespace {

enum class Kind { Any, File, Directory };

void DoQueryExists(const std::string& target, bool* outExists, Kind kind, Fios::Completion& completion) {
    SceFiosStat stat{};
    const std::int32_t error = Fios::StatPath(target, stat);
    bool exists = false;
    if (error == SCE_FIOS_OK) {
        const bool directory = (stat.statFlags & SCE_FIOS_STAT_DIRECTORY) != 0;
        exists = kind == Kind::Any || (kind == Kind::Directory) == directory;
    } else if (error != SCE_FIOS_ERROR_BAD_PATH) {
        completion.error = error;
        return;
    }
    completion.result = exists ? 1 : 0;
    if (outExists != nullptr && !Fios::CopyOut(outExists, &exists, sizeof(exists))) completion.error = SCE_FIOS_ERROR_BAD_PTR;
}

SceFiosOp QueryExists(const SceFiosOpAttr* attr, const char* path, bool* outExists, Kind kind) {
    Fios::OpInfo info;
    if (const std::int32_t error = Fios::CopyPath(path, info.path)) return Fios::SubmitFailed(attr, std::move(info), error);
    const std::string target = info.path;
    return Fios::Submit(attr, std::move(info), [target, outExists, kind](Fios::Completion& completion) {
        DoQueryExists(target, outExists, kind, completion);
    });
}

bool ExistsSyncFast(const SceFiosOpAttr* attr, const char* path, Kind kind) {
    std::int32_t attrError = SCE_FIOS_OK;
    if (!Fios::CanRunSyncFast(attr, attrError)) {
        if (attrError != SCE_FIOS_OK) return false;
        const SceFiosOp op = QueryExists(attr, path, nullptr, kind);
        return op >= 0 && Fios::SyncCount(op) == 1;
    }
    std::string target;
    if (Fios::CopyPath(path, target) != SCE_FIOS_OK) return false;
    Fios::Completion completion;
    DoQueryExists(target, nullptr, kind, completion);
    return completion.error == SCE_FIOS_OK && completion.result == 1;
}

std::int32_t CopyGuestPathStack(const char* source, char* dst, std::size_t maxBytes, std::size_t& outLen) {
    outLen = 0;
    const char* cursor = source;
    while (outLen < maxBytes) {
        const std::size_t pageSpace = 0x1000u - (reinterpret_cast<std::uintptr_t>(cursor) & 0xfffu);
        const std::size_t chunk = std::min(maxBytes - outLen, pageSpace);
        if (!Fios::CopyIn(dst + outLen, cursor, chunk)) return SCE_FIOS_ERROR_BAD_PTR;
        if (const void* nul = std::memchr(dst + outLen, '\0', chunk)) {
            outLen = static_cast<const char*>(nul) - dst;
            return SCE_FIOS_OK;
        }
        outLen += chunk;
        cursor += chunk;
    }
    return SCE_FIOS_ERROR_PATH_TOO_LONG;
}

int ComparePaths(const char* left, const char* right, std::size_t count, bool limited) {
    if (left == nullptr || right == nullptr) return SCE_FIOS_ERROR_BAD_PTR;
    char first[SCE_FIOS_PATH_MAX];
    char second[SCE_FIOS_PATH_MAX];
    std::size_t firstLen = 0;
    std::size_t secondLen = 0;
    if (const std::int32_t err = CopyGuestPathStack(left, first, SCE_FIOS_PATH_MAX, firstLen)) return err;
    if (const std::int32_t err = CopyGuestPathStack(right, second, SCE_FIOS_PATH_MAX, secondLen)) return err;
    const std::size_t limit = limited ? count : std::numeric_limits<std::size_t>::max();
    const std::size_t common = std::min({firstLen + 1, secondLen + 1, limit});
    for (std::size_t i = 0; i < common; ++i) {
        const auto a = static_cast<unsigned char>(first[i]);
        const auto b = static_cast<unsigned char>(second[i]);
        if (a != b) return static_cast<int>(a) - static_cast<int>(b);
        if (a == 0) return 0;
    }
    return 0;
}

std::size_t NormalizeGuestPathStack(std::string_view path, char* outBuf) {
    std::array<std::string_view, 64> stackParts{};
    std::vector<std::string_view> heapParts;
    std::size_t count = 0;
    const bool absolute = !path.empty() && path.front() == '/';
    auto pushPart = [&](std::string_view part) {
        if (heapParts.empty()) {
            if (count < stackParts.size()) {
                stackParts[count++] = part;
                return;
            }
            heapParts.assign(stackParts.begin(), stackParts.end());
        }
        heapParts.push_back(part);
    };
    auto popPart = [&]() {
        if (!heapParts.empty()) heapParts.pop_back();
        else if (count > 0) --count;
    };
    auto isEmpty = [&]() {
        return heapParts.empty() && count == 0;
    };
    auto backPart = [&]() {
        return heapParts.empty() ? stackParts[count - 1] : heapParts.back();
    };
    std::size_t start = 0;
    while (start < path.size()) {
        const std::size_t slash = path.find('/', start);
        const std::size_t end = slash == std::string_view::npos ? path.size() : slash;
        const std::string_view part = path.substr(start, end - start);
        if (part == "..") {
            if (!isEmpty() && backPart() != "..") popPart();
            else if (!absolute) pushPart(part);
        } else if (!part.empty() && part != ".") {
            pushPart(part);
        }
        start = end + 1;
    }
    std::size_t len = 0;
    if (absolute) outBuf[len++] = '/';
    const std::size_t total = heapParts.empty() ? count : heapParts.size();
    const std::string_view* items = heapParts.empty() ? stackParts.data() : heapParts.data();
    for (std::size_t i = 0; i < total; ++i) {
        if (i != 0) outBuf[len++] = '/';
        std::memcpy(outBuf + len, items[i].data(), items[i].size());
        len += items[i].size();
    }
    if (len == 0) outBuf[len++] = '.';
    while (len > 1 && outBuf[len - 1] == '/') --len;
    outBuf[len] = '\0';
    return len;
}

}

extern "C" {

std::size_t APS5_VABI sceFiosPathNormalize(char* output, const char* path, std::size_t capacity) {
    if (output == nullptr || path == nullptr) return static_cast<std::size_t>(SCE_FIOS_ERROR_BAD_PTR);
    char input[SCE_FIOS_PATH_MAX];
    std::size_t inputLen = 0;
    if (const std::int32_t err = CopyGuestPathStack(path, input, SCE_FIOS_PATH_MAX, inputLen)) return static_cast<std::size_t>(err);
    for (std::size_t i = 0; i < inputLen; ++i) {
        if (input[i] == '\\') input[i] = '/';
    }
    char normalized[SCE_FIOS_PATH_MAX + 2];
    const std::size_t normLen = NormalizeGuestPathStack(std::string_view(input, inputLen), normalized);
    if (normLen + 1 > capacity) {
        const char terminator = 0;
        if (capacity != 0 && !Fios::CopyOut(output, &terminator, 1)) return static_cast<std::size_t>(SCE_FIOS_ERROR_BAD_PTR);
        return capacity + 1;
    }
    if (!Fios::CopyOut(output, normalized, normLen + 1)) return static_cast<std::size_t>(SCE_FIOS_ERROR_BAD_PTR);
    return normLen + 1;
}

int APS5_VABI sceFiosPathcmp(const char* left, const char* right) {
    return ComparePaths(left, right, 0, false);
}

int APS5_VABI sceFiosPathncmp(const char* left, const char* right, std::size_t count) {
    return ComparePaths(left, right, count, true);
}

SceFiosOp APS5_VABI sceFiosExists(const SceFiosOpAttr* attr, const char* path, bool* outExists) {
    return QueryExists(attr, path, outExists, Kind::Any);
}

bool APS5_VABI sceFiosExistsSync(const SceFiosOpAttr* attr, const char* path) {
    return ExistsSyncFast(attr, path, Kind::Any);
}

SceFiosOp APS5_VABI sceFiosFileExists(const SceFiosOpAttr* attr, const char* path, bool* outExists) {
    return QueryExists(attr, path, outExists, Kind::File);
}

bool APS5_VABI sceFiosFileExistsSync(const SceFiosOpAttr* attr, const char* path) {
    return ExistsSyncFast(attr, path, Kind::File);
}

SceFiosOp APS5_VABI sceFiosDirectoryExists(const SceFiosOpAttr* attr, const char* path, bool* outExists) {
    return QueryExists(attr, path, outExists, Kind::Directory);
}

bool APS5_VABI sceFiosDirectoryExistsSync(const SceFiosOpAttr* attr, const char* path) {
    return ExistsSyncFast(attr, path, Kind::Directory);
}

static void DoQuerySize(const std::string& target, Fios::Completion& completion) {
    SceFiosStat stat{};
    if (const std::int32_t error = Fios::StatPath(target, stat)) {
        completion.error = error;
    } else if ((stat.statFlags & SCE_FIOS_STAT_DIRECTORY) != 0) {
        completion.error = SCE_FIOS_ERROR_NOT_A_FILE;
    } else {
        completion.result = stat.fileSize;
    }
}

static SceFiosOp QuerySize(const SceFiosOpAttr* attr, const char* path) {
    Fios::OpInfo info;
    if (const std::int32_t error = Fios::CopyPath(path, info.path)) return Fios::SubmitFailed(attr, std::move(info), error);
    const std::string target = info.path;
    return Fios::Submit(attr, std::move(info), [target](Fios::Completion& completion) {
        DoQuerySize(target, completion);
    });
}

SceFiosOp APS5_VABI sceFiosFileGetSize(const SceFiosOpAttr* attr, const char* path) {
    return QuerySize(attr, path);
}

SceFiosSize APS5_VABI sceFiosFileGetSizeSync(const SceFiosOpAttr* attr, const char* path) {
    std::int32_t attrError = SCE_FIOS_OK;
    if (!Fios::CanRunSyncFast(attr, attrError)) {
        return attrError != SCE_FIOS_OK ? attrError : Fios::SyncCount(QuerySize(attr, path));
    }
    std::string target;
    if (const std::int32_t error = Fios::CopyPath(path, target)) return error;
    Fios::Completion completion;
    DoQuerySize(target, completion);
    return completion.error != SCE_FIOS_OK ? completion.error : completion.result;
}

static void DoQueryStat(const std::string& target, SceFiosStat* outStatus, Fios::Completion& completion) {
    SceFiosStat stat{};
    if (const std::int32_t error = Fios::StatPath(target, stat)) {
        completion.error = error;
    } else if (outStatus == nullptr || !Fios::CopyOut(outStatus, &stat, sizeof(stat))) {
        completion.error = SCE_FIOS_ERROR_BAD_PTR;
    }
}

static SceFiosOp QueryStat(const SceFiosOpAttr* attr, const char* path, SceFiosStat* outStatus) {
    Fios::OpInfo info;
    if (const std::int32_t error = Fios::CopyPath(path, info.path)) return Fios::SubmitFailed(attr, std::move(info), error);
    const std::string target = info.path;
    return Fios::Submit(attr, std::move(info), [target, outStatus](Fios::Completion& completion) {
        DoQueryStat(target, outStatus, completion);
    });
}

SceFiosOp APS5_VABI sceFiosStat(const SceFiosOpAttr* attr, const char* path, SceFiosStat* outStatus) {
    return QueryStat(attr, path, outStatus);
}

int APS5_VABI sceFiosStatSync(const SceFiosOpAttr* attr, const char* path, SceFiosStat* outStatus) {
    std::int32_t attrError = SCE_FIOS_OK;
    if (!Fios::CanRunSyncFast(attr, attrError)) {
        return attrError != SCE_FIOS_OK ? attrError : Fios::SyncStatus(QueryStat(attr, path, outStatus));
    }
    std::string target;
    if (const std::int32_t error = Fios::CopyPath(path, target)) return error;
    Fios::Completion completion;
    DoQueryStat(target, outStatus, completion);
    return completion.error;
}

}
