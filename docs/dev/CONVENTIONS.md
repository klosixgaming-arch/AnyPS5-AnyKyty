# Coding Conventions

### C++ Naming Conventions

- Interface names (classes containing only pure virtual methods with no implementation) start with `I`, as in C#.
- Class names and public method names use PascalCase.
- Private method and field names use camelCase.
- Function argument names use camelCase.
- Template parameter names follow the C# style: `TKey`, `TValue`, `TIterator`.

---

Comments in code can only be added to indicate areas of [technical debt](TechnicalDebt.md) (only by a human), the end of `#endif`, the end of namespace, and the licence and copyright notice of code adapted from an upstream source, as described in [AGENTS.md](../../AGENTS.md).

[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)

There's no need to add image files to the repository. You can add images to the [gist](https://gist.github.com/boykopovar/0e53f2e1426f29ecd41e3b51540b8a90) comments and paste a link into the md file.

### Host writes into guest memory

Host code that writes into guest memory through the kernel or a native library must hold a `GuestArena::HostWrite` ([GuestArena.hpp](../../core/libs/prx/libc/include/GuestArena.hpp)) over the destination range for the whole write. This covers file reads (`ReadFile`, `read`, `pread`), socket receives, `DeviceIoControl` and other calls that fill a caller's buffer.

The write watch can leave guest pages read-only between collections: every watched page on macOS, and on Windows the pages of shared views (shared memory, shared file mappings, and direct memory mapped at more than one guest address), which it tracks by write protection (see the write-watch and Windows direct-memory backing entries in [debt/libc.md](debt/libc.md)). A kernel-mode write into such a page doesn't fault into the watch. It fails instead, with `EFAULT` on macOS and `ERROR_NOACCESS` on Windows. `HostWrite` opens the pages and makes sure the write is recorded.

- A write that completes later on another thread (overlapped I/O, completion ports, asynchronous reads) is bracketed where the bytes land, not where the request was issued.
- Ordinary CPU stores from host C++ code need no bracket: the write watch records them (through a fault where the page is protected).
- `GuestWritable_nid_no_patch` answers with the guest's protection, so it accepts a page that only the write watch or a read trap keeps from being written. It opens no bracket: a kernel or library write that follows it still needs one.
- A GPU import of guest memory uses `HostImportAccess`, not `HostWrite`.
- Third-party code that writes guest memory on its own (driver threads, library worker threads) can't be bracketed. List it in that library's debt file.

`python3 tools/guest_pointer_audit.py [library ...]` lists exported functions that read or write a guest pointer parameter directly (`->`, `[]`, `*`, or a raw `mem*`, `str*` or `std::copy` call) instead of through `GuestCopyIn_nid_no_patch`, `GuestCopyOut_nid_no_patch` or the `CopyGuest*` helpers in [General.hpp](../../core/libs/prx/libc/include/General.hpp), which report unmapped or unwritable memory instead of faulting. The error such an export returns is decided per function; `--json` prints the findings for scripts. It is a report by default; `--require-zero` exits 1 when the named libraries report any finding, and one CTest uses it for `libSceVideoOut` only. Taking a field or element address (`&param->field`, `&param[i]`) for a non-exported library helper whose parameter only checks for null and forwards to those safe copy helpers (directly or through other such helpers) is not reported. A callee that only compares the address it receives is listed in the tool (`FreeTypeIsRegisteredBitmap_nid_no_patch`, an `extern "C"` function), and passing `&param->field` to it is not reported either. By default it sees only accesses in the export's own body. `--follow-helpers` also follows a pointer that is passed on by name to a non-exported function of the same library and names the call chain that accesses it. The called function is looked up by name and number of arguments; namespaces are not compared, so check the named helper when several share a name. Assignments are not tracked either: a parameter that the export or a helper points at its own checked copy before the access is still listed. Member calls, functions of other libraries and pointers copied to a local are not followed, so an empty report does not prove a library safe.

A JSON finding gives the library, repository-relative source file, function, and parameter name. Its `line` points to
the first access found for that parameter in the definition. `kinds` lists the distinct access forms found there, so
several uses of one parameter can share a finding. With `--follow-helpers`, `kinds` can also hold `helper call`, `line`
can point to that call, and `helpers` then lists the call chains as in `Push > Emit`.

The checked copies cost more than a plain store. On Linux x86_64, `GuestCopyIn_nid_no_patch` and `GuestCopyOut_nid_no_patch` use a copy guarded by a fault handler (`GuestFaultCopy`) once its handlers are installed. With `APS5_GUEST_COPY_SYSCALL` set, when the handlers fail to install, and on other Linux hosts, they fall back to a `process_vm_readv` or `process_vm_writev` system call. On that system call path a write measured about 330 ns per output in [#20589](https://github.com/boykopovar/AnyPS5/pull/20589) (`modf` and `modff` on an i7-13700K, against 1.3-1.4 ns for a plain store); reads and the fault-guarded copy are not measured. On Windows both directions first try the guest arena's own copy (`GuestArenaCopyOwned_nid_no_patch`, `GuestArenaStoreOwned_nid_no_patch`); when that does not apply, a `GuestCopyIn_nid_no_patch` call goes through `CopyGuestBytes` to one `ReadProcessMemory` call, and a `GuestCopyOut_nid_no_patch` call walks the range with `VirtualQuery` before it writes (neither measured). Build an output in a host buffer and write it with one copy rather than one per element or per character. A frequently called export can still receive an invalid pointer, so keep a direct guest access only where its cost is measured and the library's debt file records the pointer assumption.

### Page tracking tokens

With `APS5_PAGE_TRACK=1` on Windows, a reader that keeps a copy of guest memory can hold tokens of the page tracking table: `GuestPageTrackArm`, `GuestPageTrackRearm`, `GuestPageTrackTokens`, `GuestPageTrackCleanSince` and `GuestPageTrackReasons` in [GuestPageTrack.hpp](../../core/libs/prx/libc/include/GuestPageTrack.hpp), wrapped for the AGC driver as `ArmBlocks`, `RearmWritten`, `ArmedTokens`, `ArmedCleanSince` and `UnarmedReason` in [GuestMemory.hpp](../../core/libs/prx/libSceAgcDriver/Execution/include/GuestMemory.hpp). One token stands for one 64 KiB block. Every call takes one entry per block the range touches, entry 0 for the block that holds the range's address, and refuses any other count.

- A token is the word of an armed block: never 0, always below 2^63. A block that is not armed gets 0.
- A token holds while its block has stayed armed since the token was returned. A CPU write to the block faults first and ends it. So do a hold (`HostWrite`, a pin), a host import, a bar (`GuestPageTrackKeepOpen`, a protection other than read-write), any other protection change through the arena, and the unmapping of the block.
- A token that ended never holds again, and no later arming of the same address returns it: each arming advances a serial kept in the word, and the serial survives the unmapping.
- The reader takes the token first and reads the bytes after. A write that landed before the block was protected is in those bytes; a write after the token ends it. `GuestPageTrackRearm` names the 4 KiB pages written since a token only while no collect took them; otherwise it reports every page.
- A token says nothing about a kernel write that was pending when the block was protected, nor, by itself, about GPU writes, which go around the page tables. An imported block is therefore never armed, unless `APS5_ARM_READ_IMPORTS=1`: then it is armed while the GPU only reads it, and driver code that lets the GPU write guest memory must call `GuestMemory::AnnounceGpuWrite` over the range before a later reader can see the write. `Recorder::noteWrite`, the tracker's marks (`MarkWritten`, `MarkPossiblyWritten`) and its loss of coverage (`Unwatch`) already do; a GPU write that reaches guest memory by another path has to announce itself. The announcement opens the blocks, ends their tokens and bars them while the write may still be in flight: until every GPU flight begun before the announcement has ended (`GuestMemory::BeginGpuFlight`, `EndGpuFlight`) and the announcement is two frames old. A flight is a command buffer from before its first command is recorded until the GPU has finished it; `Recorder` batches and `CommandBatch` are flights, and code that submits GPU writes into guest memory in another command buffer must begin a flight before it announces them and end it only once the GPU is done. A range that loses coverage (`Unwatch`) is barred until `Rewatch` covers its whole block again, and the mark of that moment then expires like an announcement. `APS5_NO_GPU_WRITE_MARK_EXPIRY=1` bars an announced block until it is unmapped.
- Arming protects the block first and resets its write watch after; the pages that reset reports stay pending for the collect that covers them, so the write tracker of the driver loses none.
- A request arms a block whatever its collects found, without the wait of 1 to 64 frames that a collect observes. Two limits remain, counted in the frames the AGC driver reports: a block that faulted twice in a frame is not armed again on request before the next frame, and a block that faulted in three of its last eight frames rests for 64 frames. `GuestPageTrackReasons` tells both apart, with the frames left, so that a reader can stop asking and treat the block as rewritten every frame.
### Host-only test executables

A host-only test executable (one that links no guest library) whose sources inherit the `-fno-asynchronous-unwind-tables` policy of `core/libs/CMakeLists.txt`, and that is built for MinGW, must call `configure_host_test_executable(<target>)` (root `CMakeLists.txt`) after `add_test_executable`. On MinGW only, it adds `-fasynchronous-unwind-tables` to the executable's compile options and `-static -static-libgcc -static-libstdc++` to its link options, and nothing else.

The guest `libc` provides `__gxx_personality_v0`; a host-only link doesn't get it. On a DWARF-exception MinGW toolchain an object with a landing pad then fails to link. Test executables defined in the root `CMakeLists.txt` do not inherit that policy, so they do not need the helper; nor do test executables that link a guest library, or non-MinGW hosts.

### Thread safety annotations of the Kyty core

The Kyty core in `core/kyty/` is built by Clang with `-Wthread-safety` on Linux (`KYTY_THREAD_SAFETY`, on by default). The files listed in [KytyThreadSafety.cmake](../../core/kyty/cmake/KytyThreadSafety.cmake) build with `-Werror=thread-safety`; every other file reports the same findings as warnings.

- The macros are in [threadSafety.h](../../core/kyty/common/threadSafety.h), prefixed `KYTY_` (`KYTY_GUARDED_BY`, `KYTY_REQUIRES`, `KYTY_ACQUIRE`, `KYTY_RELEASE`, `KYTY_CAPABILITY`, `KYTY_SCOPED_CAPABILITY`, `KYTY_NO_THREAD_SAFETY_ANALYSIS`…) and empty outside Clang.
- libstdc++ does not annotate `std::mutex`, `std::scoped_lock` or `std::unique_lock`, so a lock that guards data uses the annotated types: `Common::AnnotatedMutex` with `Common::ScopedLock` or `Common::UniqueLock` (their `Native()` is what `std::condition_variable::wait` takes), `Common::Mutex` with `Common::LockGuard`, `TrackingSpinLock` with `Common::ScopedLock`.
- A member that a lock protects carries `KYTY_GUARDED_BY(<lock>)`; a function that expects the lock held carries `KYTY_REQUIRES(<lock>)`; the predicate lambda of a `wait` that reads guarded data carries it too.
- `KYTY_NO_THREAD_SAFETY_ANALYSIS` is for the code the analysis cannot follow: a lock taken conditionally, handed from one lambda to another, or a read that is lock-free on purpose. Give such a read a named function (`RegionManager::IsModifiedUnlocked`) so a search finds it.
- `kyty_shim_thread_safety_accepts` and `kyty_shim_thread_safety_rejects` compile two small sources with `-Werror=thread-safety`: the first must pass, the second, which reads a guarded member and calls a `KYTY_REQUIRES` function without the lock, must print the two diagnostics. They fail if the macros stop turning into attributes.
