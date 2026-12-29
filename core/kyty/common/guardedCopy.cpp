#include "common/guardedCopy.h"

#if defined(_WIN32)

#include <windows.h>

extern "C" {
uint64_t          kyty_guarded_copy(void* destination, const void* source, uint64_t size);
extern const char kyty_guarded_copy_fault_begin[];
extern const char kyty_guarded_copy_fault_end[];
extern const char kyty_guarded_copy_resume[];
}

extern "C" [[gnu::naked, gnu::noinline]] uint64_t kyty_guarded_copy(void*, const void*, uint64_t) {
	__asm__ volatile(".globl kyty_guarded_copy_fault_begin\n\t"
	                 ".globl kyty_guarded_copy_fault_end\n\t"
	                 ".globl kyty_guarded_copy_resume\n\t"
	                 "kyty_guarded_copy_fault_begin:\n\t"
	                 "1:\n\t"
	                 "cmpq $16, %r8\n\t"
	                 "jb 2f\n\t"
	                 "movdqu (%rdx), %xmm0\n\t"
	                 "movdqu %xmm0, (%rcx)\n\t"
	                 "addq $16, %rdx\n\t"
	                 "addq $16, %rcx\n\t"
	                 "subq $16, %r8\n\t"
	                 "jnz 1b\n\t"
	                 "jmp kyty_guarded_copy_resume\n\t"
	                 "2:\n\t"
	                 "cmpq $8, %r8\n\t"
	                 "jb 3f\n\t"
	                 "movq (%rdx), %rax\n\t"
	                 "movq %rax, (%rcx)\n\t"
	                 "addq $8, %rdx\n\t"
	                 "addq $8, %rcx\n\t"
	                 "subq $8, %r8\n\t"
	                 "jz kyty_guarded_copy_resume\n\t"
	                 "3:\n\t"
	                 "cmpq $4, %r8\n\t"
	                 "jb 4f\n\t"
	                 "movl (%rdx), %eax\n\t"
	                 "movl %eax, (%rcx)\n\t"
	                 "addq $4, %rdx\n\t"
	                 "addq $4, %rcx\n\t"
	                 "subq $4, %r8\n\t"
	                 "jz kyty_guarded_copy_resume\n\t"
	                 "4:\n\t"
	                 "testq %r8, %r8\n\t"
	                 "jz kyty_guarded_copy_resume\n\t"
	                 "movzbl (%rdx), %eax\n\t"
	                 "movb %al, (%rcx)\n\t"
	                 "incq %rdx\n\t"
	                 "incq %rcx\n\t"
	                 "decq %r8\n\t"
	                 "jnz 4b\n\t"
	                 "kyty_guarded_copy_fault_end:\n\t"
	                 "kyty_guarded_copy_resume:\n\t"
	                 "movq %r8, %rax\n\t"
	                 "retq\n\t");
}

namespace Common {

uint64_t GuardedCopy(void* destination, const void* source, uint64_t size) noexcept {
	return size == 0 ? 0 : kyty_guarded_copy(destination, source, size);
}

bool ResumeGuardedCopy(void* context) noexcept {
	auto*      registers = static_cast<CONTEXT*>(context);
	const auto rip       = registers->Rip;
	const auto begin     = reinterpret_cast<DWORD64>(kyty_guarded_copy_fault_begin);
	const auto end       = reinterpret_cast<DWORD64>(kyty_guarded_copy_fault_end);
	if (rip < begin || rip >= end) {
		return false;
	}
	registers->Rip = reinterpret_cast<DWORD64>(kyty_guarded_copy_resume);
	return true;
}

}

#else

#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

namespace Common {

uint64_t GuardedCopy(void* destination, const void* source, uint64_t size) noexcept {
	if (size == 0) {
		return 0;
	}
	static const int mem = ::open("/proc/self/mem", O_RDONLY | O_CLOEXEC);
	if (mem < 0) {
		return size;
	}
	auto*       dst    = static_cast<uint8_t*>(destination);
	const auto* src    = static_cast<const uint8_t*>(source);
	uint64_t    copied = 0;
	while (copied < size) {
		const auto done = ::pread(mem, dst + copied, static_cast<size_t>(size - copied),
		                          static_cast<off_t>(reinterpret_cast<uintptr_t>(src + copied)));
		if (done < 0 && errno == EINTR) {
			continue;
		}
		if (done <= 0) {
			break;
		}
		copied += static_cast<uint64_t>(done);
	}
	return size - copied;
}

}

#endif
