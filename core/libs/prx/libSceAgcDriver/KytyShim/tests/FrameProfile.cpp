#include "common/frameProfile.h"
#include "common/skipLog.h"
#include "graphics/host_gpu/renderer/pipeline/graphicsDefects.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace Profile = Common::FrameProfile;
using Profile::Counter;
using Profile::Scope;
using Profile::Stage;

constexpr const char* Name = "kyty_shim_frame_profile";

void Spin(std::chrono::microseconds span) {
	const auto until = std::chrono::steady_clock::now() + span;
	while (std::chrono::steady_clock::now() < until) {
	}
}

void SleepAtLeast(std::chrono::milliseconds span) {
	const auto until = std::chrono::steady_clock::now() + span;
	for (;;) {
		const auto now = std::chrono::steady_clock::now();
		if (now >= until) return;
		std::this_thread::sleep_for(until - now);
	}
}

void Dispatch(std::chrono::microseconds tables) {
	const Profile::Operation dispatch(Stage::Dispatch, Profile::OpKind::Dispatch);
	Profile::Count(Counter::Dispatches);
	Profile::NoteShader(0x1234);
	{
		const Scope lookup(Stage::PipelineLookup);
		Spin(std::chrono::microseconds(100));
	}
	{
		const Scope prepare(Stage::PrepareBindings);
		const Scope table(Stage::Tables);
		Profile::Count(Counter::TableSlotsResolved, 100);
		Spin(tables);
	}
	{
		const Scope commit(Stage::Commit);
		const Scope writes(Stage::DescriptorWrites);
		Profile::Count(Counter::DescriptorsWritten, 5);
		Spin(std::chrono::microseconds(200));
	}
}

class FakeGpu final: public Profile::GpuTimer {
public:
	Result Read(int32_t slot, Profile::GpuFrame& frame) override {
		if (slot == 7) return Result::Pending;
		frame.busy_ms                                    = 5.0;
		frame.span_ms                                    = 6.0;
		frame.buffers                                    = 3;
		frame.detailed                                   = slot == 1;
		frame.by[static_cast<size_t>(Profile::GpuOp::Dispatch)] = 4.0;
		frame.by[static_cast<size_t>(Profile::GpuOp::Barrier)]  = 1.0;
		frame.top[0]    = {0xabcd, 3.5, 2, Profile::GpuOp::Dispatch};
		frame.top_count = frame.detailed ? 1 : 0;
		return Result::Ready;
	}
	void Abandon(int32_t slot) override { abandoned.push_back(slot); }
	void Collect() override {}

	std::vector<int32_t> abandoned;
};

void Churn(int batches, int per_batch) {
	for (int batch = 0; batch < batches; ++batch) {
		std::vector<std::thread> threads;
		for (int index = 0; index < per_batch; ++index) {
			threads.emplace_back([] {
				Profile::Count(Counter::GuestSubmits);
				const Scope flip_wait(Stage::WaitFlip);
				Spin(std::chrono::microseconds(50));
			});
		}
		for (auto& thread: threads) thread.join();
		Profile::EndFrame(-1);
		std::this_thread::sleep_for(std::chrono::milliseconds(25));
	}
}

}

int main(int argc, char** argv) {
	if (argc != 2) {
		std::fprintf(stderr, "usage: %s <directory>\n", argv[0]);
		return 2;
	}
	{
		const Scope before(Stage::Tables);
	}
	if (Profile::On()) {
		std::fprintf(stderr, "%s: FAILED: the profile is on before it starts\n", Name);
		return 1;
	}
	const auto failures = Profile::FailureSerial();
	Profile::Failure(Profile::EventKind::NullImage, Profile::OpKind::None, 0x99, "incompatible view");
	if (Profile::FailureSerial() != failures) {
		std::fprintf(stderr, "%s: FAILED: the disabled profile recorded a failure\n", Name);
		return 1;
	}
	if (!Profile::Start(argv[1], 0, 300)) {
		std::fprintf(stderr, "%s: FAILED: cannot start the profile in %s\n", Name, argv[1]);
		return 1;
	}
	FakeGpu gpu;
	Profile::SetGpuTimer(&gpu);
	Profile::NameThread("Thread_GpuExecute");
	std::atomic<bool> stop {false};
	std::atomic<bool> record_ready {false};
	std::thread       record([&stop, &record_ready] {
        Profile::NameThread("Thread_GpuRecord");
        while (!stop.load(std::memory_order_relaxed)) {
            {
                const Scope idle(Stage::Idle);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const Scope replay(Stage::Replay);
            const Scope submit(Stage::Submit);
            Profile::Count(Counter::Submits);
            {
                const Scope lock(Stage::QueueLock);
                Spin(std::chrono::microseconds(50));
            }
            const Scope vk_submit(Stage::VkSubmit);
            Spin(std::chrono::microseconds(150));
            record_ready.store(true, std::memory_order_release);
        }
    });
	while (!record_ready.load(std::memory_order_acquire)) {
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	for (int frame = 0; frame < 10; ++frame) {
		Profile::Count(Counter::GuestSubmits);
		if (frame == 0) {
			Profile::Count(Counter::HostImportQueries, 2);
			Profile::Count(Counter::HostImportRequestedBytes, 128ull << 20u);
			Profile::Count(Counter::HostImportFallbacks);
			Profile::Count(Counter::HostImportFallbackBytes, 64ull << 20u);
			Profile::Event(Profile::EventKind::Stall, Profile::OpKind::Dispatch, 0x55, 0x66, 12.5,
			               "compute-wait generic-unbound:cs");
			Profile::Count(Counter::ComputeCompileDefects);
			Profile::Tally(Profile::EventKind::Defect, Profile::OpKind::Dispatch, 0xaa,
			               "DEFECT: compute pipeline compiled after startup");
			Libs::Graphics::GraphicsDefects::NoteDrawing();
			Libs::Graphics::GraphicsDefects::Note(Libs::Graphics::GraphicsDefects::Kind::FragmentShader, "link",
			                                      std::chrono::milliseconds(3), 0xbb);
			for (int skip = 0; skip < 2; ++skip) {
				Common::SkipLog::Lost(Common::SkipLog::Kind::Draw, Common::SkipLog::Cause::NoPipeline, 0x77);
			}
			for (int unbound = 0; unbound < 5; ++unbound) {
				Common::SkipLog::Lost(Common::SkipLog::Kind::Draw, Common::SkipLog::Cause::NoFramebuffer, 0x66);
			}
			Common::SkipLog::Request(0x78);
			Common::SkipLog::Fail(Common::SkipLog::Cause::CompileCancelled);
			Common::SkipLog::LostAfterLookup(Common::SkipLog::Kind::Dispatch, 0x79);
			for (int fallback = 0; fallback < 5000; ++fallback) {
				Profile::Tally(Profile::EventKind::Fallback, Profile::OpKind::None, 0x88,
				               "buffer synchronized");
			}
			for (int image = 0; image < 3; ++image) {
				Profile::Failure(Profile::EventKind::NullImage, Profile::OpKind::None, 0x99, "incompatible view",
				                 "R8G8B8A8Unorm as R32Uint");
			}
			{
				const Scope flip(Stage::Flip);
				const Scope flush(Stage::Flush);
				Profile::NoteSubmit();
				Profile::NoteSubmit();
			}
			{
				const Scope readback(Stage::Readback);
				Profile::NoteSubmit();
				const Scope wait(Stage::WaitGpu);
				SleepAtLeast(std::chrono::milliseconds(3));
			}
		}
		for (int dispatch = 0; dispatch < 4; ++dispatch) Dispatch(std::chrono::microseconds(1000));
		{
			const Scope idle(Stage::Idle);
			SleepAtLeast(std::chrono::milliseconds(2));
		}
		Profile::EndFrame(frame == 1 ? 1 : frame == 2 ? 2 : -1);
	}
	Dispatch(std::chrono::microseconds(1100000));
	Profile::EndFrame(-1);
	{
		const Scope readback(Stage::Readback);
		const Scope wait(Stage::WaitGpu);
		SleepAtLeast(std::chrono::milliseconds(700));
	}
	Profile::EndFrame(-1);
	Churn(10, 30);
	std::thread resolve([] {
		Profile::Count(Counter::Callbacks);
		Profile::NameThread("Thread_GpuResolve");
		const Scope stage(Stage::Resolve);
		Spin(std::chrono::microseconds(3000));
	});
	resolve.join();
	Profile::EndFrame(-1);
	Dispatch(std::chrono::microseconds(500));
	Profile::EndFrame(7);
	stop.store(true, std::memory_order_relaxed);
	record.join();
	Profile::Stop();
	if (gpu.abandoned != std::vector<int32_t> {7}) {
		std::fprintf(stderr, "%s: FAILED: the pending GPU slot was not abandoned at the stop\n", Name);
		return 1;
	}
	std::printf("%s: ok %s\n", Name, argv[1]);
	return 0;
}
