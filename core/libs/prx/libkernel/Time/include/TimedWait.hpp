#ifndef CORE_LIBS_PRX_LIBKERNEL_TIME_INCLUDE_TIMEDWAIT_HPP
#define CORE_LIBS_PRX_LIBKERNEL_TIME_INCLUDE_TIMEDWAIT_HPP

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#elif !defined(_WIN32)
#include <semaphore.h>
#endif

namespace TimedWait {
struct GuestClockSource {
    std::uint64_t (*now)();
    bool (*paused)();
    bool (*initialThread)();
};

class Condition;
class QueueLock;
struct Waiter;
struct ThreadExitCleanupNode;

extern "C" {
bool TimedWait_Coarse_nid_no_patch();
std::uint64_t TimedWait_TimerLateNanos_nid_no_patch();
void TimedWait_BindThreadWaitState_nid_no_patch(std::atomic<int>* state, std::atomic<int>* queuedDeliveries);
void TimedWait_SetGuestClockSource_nid_no_patch(const GuestClockSource* source);
void TimedWait_FollowGuestClock_nid_no_patch();
bool TimedWait_GuestClockPaused_nid_no_patch();
bool TimedWait_FollowsGuestClock_nid_no_patch();
void TimedWait_HostClockScopeEnter_nid_no_patch();
void TimedWait_HostClockScopeLeave_nid_no_patch();
int TimedWait_CivilClockWaitEngage_nid_no_patch();
void TimedWait_CivilClockWaitRestore_nid_no_patch(int saved);
std::uint64_t TimedWait_NowNanos_nid_no_patch();
std::uint64_t TimedWait_GuestNanos_nid_no_patch();
std::uint64_t TimedWait_ClockNanos_nid_no_patch();
std::uint64_t TimedWait_WaitNanos_nid_no_patch(std::uint64_t deadlineNanos);
std::uint64_t TimedWait_GuestSpanWaitNanos_nid_no_patch(std::uint64_t remainingNanos);
std::uint64_t TimedWait_DeadlineNanos_nid_no_patch(std::uint64_t microseconds);
std::uint64_t TimedWait_RemainingMicros_nid_no_patch(std::uint64_t deadlineNanos);
std::uint64_t TimedWait_WaitMicros_nid_no_patch(std::uint64_t deadlineNanos);
void TimedWait_SleepNanos_nid_no_patch(std::uint64_t nanos);
void TimedWait_SleepUntil_nid_no_patch(std::uint64_t deadlineNanos);
bool TimedWait_SleepNanosUnlessChanged_nid_no_patch(std::uint64_t nanos, const std::atomic<std::uint64_t>* counter, std::uint64_t observed, std::uint64_t requestedNanos);
void TimedWait_WakeChangeSleepers_nid_no_patch();
void TimedWait_DeliveryDeferralEnter_nid_no_patch();
void TimedWait_DeliveryDeferralLeave_nid_no_patch();
void TimedWait_DeliverDeferred_nid_no_patch();
void TimedWait_RegisterThreadExitCleanup_nid_no_patch(ThreadExitCleanupNode* node, void (*run)(void*), void* argument);
void TimedWait_UnregisterThreadExitCleanup_nid_no_patch(ThreadExitCleanupNode* node);
void TimedWait_RunThreadExitCleanup_nid_no_patch();
void TimedWait_ReleaseAbandonedWaits_nid_no_patch();
void TimedWait_ConditionNotifyOne_nid_no_patch(Condition* condition);
void TimedWait_ConditionNotifyAll_nid_no_patch(Condition* condition);
Waiter* TimedWait_ConditionEnqueue_nid_no_patch(Condition* condition);
void TimedWait_ConditionUnlink_nid_no_patch(Condition* condition, Waiter* waiter);
void TimedWait_ConditionAbandon_nid_no_patch(Condition* condition, Waiter* waiter);
void TimedWait_ConditionWaitSignal_nid_no_patch(Condition* condition, Waiter* waiter);
bool TimedWait_ConditionWaitSignalUntil_nid_no_patch(Condition* condition, Waiter* waiter, std::uint64_t deadlineNanos);
#ifndef _WIN32
void TimedWait_ConditionRetireWaiter_nid_no_patch(Condition* condition, Waiter* waiter);
bool TimedWait_DeferDelivery_nid_no_patch(int signum);
bool TimedWait_DeliveryAllowed_nid_no_patch();
bool TimedWait_DeliveryDeferred_nid_no_patch();
void TimedWait_DeliverableWaitEnter_nid_no_patch();
void TimedWait_DeliverableWaitLeave_nid_no_patch();
bool TimedWait_InSuspendSafeWait_nid_no_patch();
int TimedWait_SuspendSafeWaitEnter_nid_no_patch();
void TimedWait_SuspendSafeWaitLeave_nid_no_patch(int depth);
int TimedWait_SuspendSafeWaitHiddenEnter_nid_no_patch();
void TimedWait_SuspendSafeWaitHiddenLeave_nid_no_patch(int depth);
int TimedWait_SuspendSafeWaitHiddenResumeAt_nid_no_patch(int depth, std::uint64_t interruptedRip, std::uint64_t interruptedRsp, std::uint64_t rip, std::uint64_t rsp);
void TimedWait_SingleWaiterConditionInit_nid_no_patch(void* semaphore);
void TimedWait_SingleWaiterConditionDestroy_nid_no_patch(void* semaphore);
void TimedWait_SingleWaiterConditionNotifyOne_nid_no_patch(void* semaphore);
bool TimedWait_SingleWaiterConditionWaitSignal_nid_no_patch(void* semaphore, const std::uint64_t* deadlineNanos);
#else
void TimedWait_QueueLockLock_nid_no_patch(QueueLock* lock);
void TimedWait_QueueLockUnlock_nid_no_patch(QueueLock* lock);
void TimedWait_QueueForDeliveryDrain_nid_no_patch(unsigned long thread, const std::atomic<bool>* targetFinished, std::atomic<int>* targetQueued, bool (*run)(void*), void* argument);
void TimedWait_NoteApcDelivered_nid_no_patch();
bool TimedWait_ReapDeliveryDrain_nid_no_patch();
std::size_t TimedWait_DeliveryDrainPending_nid_no_patch();
void TimedWait_SetDeliveryDrainPostHook_nid_no_patch(void (*hook)());
void TimedWait_SpinPause_nid_no_patch();
Waiter* TimedWait_BeginPark_nid_no_patch(const void* key);
bool TimedWait_FinishPark_nid_no_patch(const void* key, Waiter* waiter, const std::uint64_t* deadlineNanos);
void TimedWait_CancelPark_nid_no_patch(const void* key, Waiter* waiter);
void TimedWait_Unpark_nid_no_patch(const void* key);
#endif
}

inline bool Coarse() { return TimedWait_Coarse_nid_no_patch(); }
inline std::uint64_t TimerLateNanos() { return TimedWait_TimerLateNanos_nid_no_patch(); }
inline void BindThreadWaitState(std::atomic<int>* state, std::atomic<int>* queuedDeliveries = nullptr) {
    TimedWait_BindThreadWaitState_nid_no_patch(state, queuedDeliveries);
}
inline void SetGuestClockSource(const GuestClockSource* source) { TimedWait_SetGuestClockSource_nid_no_patch(source); }
inline void FollowGuestClock() { TimedWait_FollowGuestClock_nid_no_patch(); }
inline bool GuestClockPaused() { return TimedWait_GuestClockPaused_nid_no_patch(); }
inline bool FollowsGuestClock() { return TimedWait_FollowsGuestClock_nid_no_patch(); }

class HostClockScope {
public:
    HostClockScope() { TimedWait_HostClockScopeEnter_nid_no_patch(); }
    ~HostClockScope() { TimedWait_HostClockScopeLeave_nid_no_patch(); }
    HostClockScope(const HostClockScope&) = delete;
    HostClockScope& operator=(const HostClockScope&) = delete;
};

inline std::uint64_t NowNanos() { return TimedWait_NowNanos_nid_no_patch(); }
inline std::uint64_t GuestNanos() { return TimedWait_GuestNanos_nid_no_patch(); }
inline std::uint64_t ClockNanos() { return TimedWait_ClockNanos_nid_no_patch(); }
inline std::uint64_t WaitNanos(std::uint64_t deadlineNanos) { return TimedWait_WaitNanos_nid_no_patch(deadlineNanos); }
inline std::uint64_t GuestSpanWaitNanos(std::uint64_t remainingNanos) { return TimedWait_GuestSpanWaitNanos_nid_no_patch(remainingNanos); }
inline std::uint64_t DeadlineNanos(std::uint64_t microseconds) { return TimedWait_DeadlineNanos_nid_no_patch(microseconds); }
inline std::uint64_t RemainingMicros(std::uint64_t deadlineNanos) { return TimedWait_RemainingMicros_nid_no_patch(deadlineNanos); }
inline std::uint64_t WaitMicros(std::uint64_t deadlineNanos) { return TimedWait_WaitMicros_nid_no_patch(deadlineNanos); }

class CivilClockWait {
public:
    CivilClockWait() = default;
    explicit CivilClockWait(bool civil) {
        if (civil) Engage();
    }
    ~CivilClockWait() {
        if (engaged) TimedWait_CivilClockWaitRestore_nid_no_patch(saved);
    }
    CivilClockWait(const CivilClockWait&) = delete;
    CivilClockWait& operator=(const CivilClockWait&) = delete;
    void Engage() {
        if (engaged) return;
        saved = TimedWait_CivilClockWaitEngage_nid_no_patch();
        engaged = true;
    }

private:
    int saved = 0;
    bool engaged = false;
};
inline void SleepNanos(std::uint64_t nanos) { TimedWait_SleepNanos_nid_no_patch(nanos); }
inline void SleepUntil(std::uint64_t deadlineNanos) { TimedWait_SleepUntil_nid_no_patch(deadlineNanos); }
inline bool SleepNanosUnlessChanged(std::uint64_t nanos, const std::atomic<std::uint64_t>& counter, std::uint64_t observed, std::uint64_t requestedNanos) {
    return TimedWait_SleepNanosUnlessChanged_nid_no_patch(nanos, &counter, observed, requestedNanos);
}
inline void WakeChangeSleepers() { TimedWait_WakeChangeSleepers_nid_no_patch(); }

class DeliveryDeferral {
public:
    DeliveryDeferral() { TimedWait_DeliveryDeferralEnter_nid_no_patch(); }
    ~DeliveryDeferral() { TimedWait_DeliveryDeferralLeave_nid_no_patch(); }
    DeliveryDeferral(const DeliveryDeferral&) = delete;
    DeliveryDeferral& operator=(const DeliveryDeferral&) = delete;
};

inline void DeliverDeferred() { TimedWait_DeliverDeferred_nid_no_patch(); }

#ifndef _WIN32
inline void HoldDelivery() { TimedWait_DeliveryDeferralEnter_nid_no_patch(); }
inline void ReleaseDelivery() { TimedWait_DeliveryDeferralLeave_nid_no_patch(); }

template <class Mutex>
class DeferredDeliveryLock {
public:
    explicit DeferredDeliveryLock(Mutex& mutex) : lock(mutex) {}
    DeferredDeliveryLock(const DeferredDeliveryLock&) = delete;
    DeferredDeliveryLock& operator=(const DeferredDeliveryLock&) = delete;

private:
    struct Hold {
        Hold() { HoldDelivery(); }
        ~Hold() {
            ReleaseDelivery();
            DeliverDeferred();
        }
        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;
    };

    Hold hold;
    std::lock_guard<Mutex> lock;
};

template <class Mutex>
class DeferredUniqueLock {
public:
    DeferredUniqueLock() = default;
    explicit DeferredUniqueLock(Mutex& mutex) : hold(true), lock(mutex) {}
    DeferredUniqueLock(DeferredUniqueLock&& other) noexcept
        : hold(std::move(other.hold)), lock(std::move(other.lock)) {}
    DeferredUniqueLock& operator=(DeferredUniqueLock&& other) noexcept {
        if (this != &other) {
            unlock();
            hold = std::move(other.hold);
            lock = std::move(other.lock);
        }
        return *this;
    }
    ~DeferredUniqueLock() { unlock(); }
    DeferredUniqueLock(const DeferredUniqueLock&) = delete;
    DeferredUniqueLock& operator=(const DeferredUniqueLock&) = delete;
    [[nodiscard]] bool owns_lock() const noexcept { return lock.owns_lock(); }
    explicit operator bool() const noexcept { return lock.owns_lock(); }
    void unlock() {
        if (lock.owns_lock()) lock.unlock();
        hold.Release();
    }

private:
    struct Hold {
        Hold() = default;
        explicit Hold(bool engage) : active(engage) {
            if (active) HoldDelivery();
        }
        Hold(Hold&& other) noexcept : active(std::exchange(other.active, false)) {}
        Hold& operator=(Hold&& other) noexcept {
            if (this != &other) {
                Release();
                active = std::exchange(other.active, false);
            }
            return *this;
        }
        ~Hold() { Release(); }
        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;
        void Release() {
            if (std::exchange(active, false)) {
                ReleaseDelivery();
                DeliverDeferred();
            }
        }
        bool active = false;
    };

    Hold hold;
    std::unique_lock<Mutex> lock;
};

inline bool DeliveryAllowed() { return TimedWait_DeliveryAllowed_nid_no_patch(); }
inline bool DeliveryDeferred() { return TimedWait_DeliveryDeferred_nid_no_patch(); }

class DeliverableWait {
public:
    DeliverableWait() { TimedWait_DeliverableWaitEnter_nid_no_patch(); }
    ~DeliverableWait() { TimedWait_DeliverableWaitLeave_nid_no_patch(); }
    DeliverableWait(const DeliverableWait&) = delete;
    DeliverableWait& operator=(const DeliverableWait&) = delete;
};
#else
template <class Mutex>
using DeferredDeliveryLock = std::lock_guard<Mutex>;

template <class Mutex>
using DeferredUniqueLock = std::unique_lock<Mutex>;

class DeliverableWait {
public:
    DeliverableWait() = default;
    DeliverableWait(const DeliverableWait&) = delete;
    DeliverableWait& operator=(const DeliverableWait&) = delete;
};
#endif

struct ThreadExitCleanupNode {
    ThreadExitCleanupNode* next = nullptr;
    void (*run)(void*) = nullptr;
    void* argument = nullptr;
};

inline void RegisterThreadExitCleanup(ThreadExitCleanupNode* node, void (*run)(void*), void* argument) {
    TimedWait_RegisterThreadExitCleanup_nid_no_patch(node, run, argument);
}
inline void UnregisterThreadExitCleanup(ThreadExitCleanupNode* node) {
    TimedWait_UnregisterThreadExitCleanup_nid_no_patch(node);
}
inline void RunThreadExitCleanup() { TimedWait_RunThreadExitCleanup_nid_no_patch(); }
inline void ReleaseAbandonedWaits() { TimedWait_ReleaseAbandonedWaits_nid_no_patch(); }

class ThreadExitCleanup {
public:
    ThreadExitCleanup() = default;
    ~ThreadExitCleanup() { UnregisterThreadExitCleanup(&node); }
    ThreadExitCleanup(const ThreadExitCleanup&) = delete;
    ThreadExitCleanup& operator=(const ThreadExitCleanup&) = delete;

    void Register(void (*run)(void*), void* argument) {
        RegisterThreadExitCleanup(&node, run, argument);
    }
    void Unregister() { UnregisterThreadExitCleanup(&node); }

private:
    ThreadExitCleanupNode node{};
};

#ifdef _WIN32
inline void QueueForDeliveryDrain(unsigned long thread, const std::atomic<bool>* targetFinished, std::atomic<int>* targetQueued, bool (*run)(void*), void* argument) {
    TimedWait_QueueForDeliveryDrain_nid_no_patch(thread, targetFinished, targetQueued, run, argument);
}
inline void NoteApcDelivered() { TimedWait_NoteApcDelivered_nid_no_patch(); }
inline bool ReapDeliveryDrain() { return TimedWait_ReapDeliveryDrain_nid_no_patch(); }
inline std::size_t DeliveryDrainPending() { return TimedWait_DeliveryDrainPending_nid_no_patch(); }
inline void SetDeliveryDrainPostHook(void (*hook)()) { TimedWait_SetDeliveryDrainPostHook_nid_no_patch(hook); }

constexpr unsigned PARK_SPINS = 1000;

inline void SpinPause() { TimedWait_SpinPause_nid_no_patch(); }
inline Waiter* BeginPark(const void* key) { return TimedWait_BeginPark_nid_no_patch(key); }
inline bool FinishPark(const void* key, Waiter* waiter, const std::uint64_t* deadlineNanos) {
    return TimedWait_FinishPark_nid_no_patch(key, waiter, deadlineNanos);
}
inline void CancelPark(const void* key, Waiter* waiter) { TimedWait_CancelPark_nid_no_patch(key, waiter); }
inline void Unpark(const void* key) { TimedWait_Unpark_nid_no_patch(key); }

template <class TTryLock>
bool ParkAcquire(const void* key, TTryLock tryLock, const std::uint64_t* deadlineNanos) {
    for (unsigned spin = 0; spin < PARK_SPINS; ++spin) {
        if (tryLock()) return true;
        SpinPause();
    }
    for (;;) {
        Waiter* waiter = BeginPark(key);
        if (tryLock()) {
            CancelPark(key, waiter);
            return true;
        }
        if (!FinishPark(key, waiter, deadlineNanos)) return tryLock();
        if (tryLock()) return true;
    }
}
#endif

template <class TTryLock, class TTryLockFor>
bool AcquireUntil(const void* key, std::uint64_t deadlineNanos, TTryLock tryLock, TTryLockFor tryLockFor) {
#ifdef _WIN32
    if (!Coarse()) return ParkAcquire(key, tryLock, &deadlineNanos);
#endif
    static_cast<void>(key);
    static_cast<void>(tryLock);
    for (;;) {
        if (tryLockFor(WaitMicros(deadlineNanos))) return true;
        if (ClockNanos() >= deadlineNanos) return false;
    }
}

#ifdef _WIN32
class QueueLock {
public:
    void lock() noexcept { TimedWait_QueueLockLock_nid_no_patch(this); }
    void unlock() noexcept { TimedWait_QueueLockUnlock_nid_no_patch(this); }

private:
    friend void TimedWait_QueueLockLock_nid_no_patch(QueueLock*);
    friend void TimedWait_QueueLockUnlock_nid_no_patch(QueueLock*);
    void* state = nullptr;
};
#endif

class Condition {
public:
    Condition() {
#ifdef _WIN32
        if (Coarse()) coarse.emplace();
#endif
    }
    ~Condition() = default;
    Condition(const Condition&) = delete;
    Condition& operator=(const Condition&) = delete;

    void NotifyOne() { TimedWait_ConditionNotifyOne_nid_no_patch(this); }
    void NotifyAll() { TimedWait_ConditionNotifyAll_nid_no_patch(this); }

    template <class TLock>
    void Wait(TLock& lock) {
#ifdef _WIN32
        if (!Coarse()) {
            Waiter* waiter = enqueue();
            lock.unlock();
            waitSignal(waiter);
            lock.lock();
            return;
        }
        CoarseWaiter registered{coarseWaiters};
        const int savedErrno = errno;
        coarse->wait(lock);
        errno = savedErrno;
#else
        Waiter* waiter;
        {
            DeliveryDeferral deferral;
            waiter = enqueue();
            lock.unlock();
        }
        DeliverDeferred();
        waitSignal(waiter);
        lock.lock();
        retireWaiter(waiter);
#endif
    }

    template <class TLock>
    bool WaitUntil(TLock& lock, std::uint64_t deadlineNanos) {
#ifdef _WIN32
        if (!Coarse()) {
            Waiter* waiter = enqueue();
            lock.unlock();
            const bool signaled = waitSignalUntil(waiter, deadlineNanos);
            lock.lock();
            return signaled;
        }
        CoarseWaiter registered{coarseWaiters};
        const int savedErrno = errno;
        bool signaled = false;
        for (;;) {
            if (coarse->wait_for(lock, std::chrono::microseconds(WaitMicros(deadlineNanos))) == std::cv_status::no_timeout) {
                signaled = true;
                break;
            }
            if (ClockNanos() >= deadlineNanos) break;
        }
        errno = savedErrno;
        return signaled;
#else
        Waiter* waiter;
        {
            DeliveryDeferral deferral;
            waiter = enqueue();
            lock.unlock();
        }
        DeliverDeferred();
        const bool signaled = waitSignalUntil(waiter, deadlineNanos);
        lock.lock();
        retireWaiter(waiter);
        return signaled;
#endif
    }

    template <class TLock, class TPredicate>
    void Wait(TLock& lock, TPredicate predicate) {
        while (!predicate()) Wait(lock);
    }

    template <class TLock, class TPredicate>
    bool WaitUntil(TLock& lock, std::uint64_t deadlineNanos, TPredicate predicate) {
        while (!predicate()) {
            if (!WaitUntil(lock, deadlineNanos)) return predicate();
        }
        return true;
    }

private:
#ifdef _WIN32
    struct CoarseWaiter {
        std::atomic<std::uint32_t>& count;
        explicit CoarseWaiter(std::atomic<std::uint32_t>& counter) : count(counter) { count.fetch_add(1, std::memory_order_seq_cst); }
        ~CoarseWaiter() { count.fetch_sub(1, std::memory_order_release); }
    };

    friend void TimedWait_ReleaseAbandonedWaits_nid_no_patch();
    friend void TimedWait_ConditionNotifyOne_nid_no_patch(Condition*);
    friend void TimedWait_ConditionNotifyAll_nid_no_patch(Condition*);
    friend Waiter* TimedWait_ConditionEnqueue_nid_no_patch(Condition*);
    friend void TimedWait_ConditionUnlink_nid_no_patch(Condition*, Waiter*);
    friend void TimedWait_ConditionAbandon_nid_no_patch(Condition*, Waiter*);
    friend void TimedWait_ConditionWaitSignal_nid_no_patch(Condition*, Waiter*);
    friend bool TimedWait_ConditionWaitSignalUntil_nid_no_patch(Condition*, Waiter*, std::uint64_t);

    Waiter* enqueue() { return TimedWait_ConditionEnqueue_nid_no_patch(this); }
    void unlink(Waiter* waiter) { TimedWait_ConditionUnlink_nid_no_patch(this, waiter); }
    void abandon(Waiter* waiter) { TimedWait_ConditionAbandon_nid_no_patch(this, waiter); }
    void waitSignal(Waiter* waiter) { TimedWait_ConditionWaitSignal_nid_no_patch(this, waiter); }
    bool waitSignalUntil(Waiter* waiter, std::uint64_t deadlineNanos) {
        return TimedWait_ConditionWaitSignalUntil_nid_no_patch(this, waiter, deadlineNanos);
    }

    QueueLock queueLock;
    Waiter* head = nullptr;
    Waiter* tail = nullptr;
    std::atomic<std::uint32_t> coarseWaiters{0};
    std::optional<std::condition_variable_any> coarse;
#else
    friend void TimedWait_ReleaseAbandonedWaits_nid_no_patch();
    friend void TimedWait_ConditionNotifyOne_nid_no_patch(Condition*);
    friend void TimedWait_ConditionNotifyAll_nid_no_patch(Condition*);
    friend Waiter* TimedWait_ConditionEnqueue_nid_no_patch(Condition*);
    friend void TimedWait_ConditionUnlink_nid_no_patch(Condition*, Waiter*);
    friend void TimedWait_ConditionAbandon_nid_no_patch(Condition*, Waiter*);
    friend void TimedWait_ConditionWaitSignal_nid_no_patch(Condition*, Waiter*);
    friend bool TimedWait_ConditionWaitSignalUntil_nid_no_patch(Condition*, Waiter*, std::uint64_t);
    friend void TimedWait_ConditionRetireWaiter_nid_no_patch(Condition*, Waiter*);

    Waiter* enqueue() { return TimedWait_ConditionEnqueue_nid_no_patch(this); }
    void unlink(Waiter* waiter) { TimedWait_ConditionUnlink_nid_no_patch(this, waiter); }
    void abandon(Waiter* waiter) { TimedWait_ConditionAbandon_nid_no_patch(this, waiter); }
    void waitSignal(Waiter* waiter) { TimedWait_ConditionWaitSignal_nid_no_patch(this, waiter); }
    bool waitSignalUntil(Waiter* waiter, std::uint64_t deadlineNanos) {
        return TimedWait_ConditionWaitSignalUntil_nid_no_patch(this, waiter, deadlineNanos);
    }
    void retireWaiter(Waiter* waiter) { TimedWait_ConditionRetireWaiter_nid_no_patch(this, waiter); }

    std::mutex queueLock;
    Waiter* head = nullptr;
    Waiter* tail = nullptr;
#endif
};

#ifdef _WIN32
using SingleWaiterCondition = Condition;
#else
inline bool DeferDelivery(int signum) { return TimedWait_DeferDelivery_nid_no_patch(signum); }
inline bool InSuspendSafeWait() { return TimedWait_InSuspendSafeWait_nid_no_patch(); }

class SuspendSafeWait {
public:
    SuspendSafeWait() : depth(TimedWait_SuspendSafeWaitEnter_nid_no_patch()) {}
    ~SuspendSafeWait() { TimedWait_SuspendSafeWaitLeave_nid_no_patch(depth); }
    SuspendSafeWait(const SuspendSafeWait&) = delete;
    SuspendSafeWait& operator=(const SuspendSafeWait&) = delete;

private:
    int depth;
};

class SuspendSafeWaitHidden {
public:
    SuspendSafeWaitHidden() : depth(TimedWait_SuspendSafeWaitHiddenEnter_nid_no_patch()) {}
    ~SuspendSafeWaitHidden() { TimedWait_SuspendSafeWaitHiddenLeave_nid_no_patch(depth); }
    SuspendSafeWaitHidden(const SuspendSafeWaitHidden&) = delete;
    SuspendSafeWaitHidden& operator=(const SuspendSafeWaitHidden&) = delete;
    void ResumeAt(std::uint64_t interruptedRip, std::uint64_t interruptedRsp, std::uint64_t rip, std::uint64_t rsp) {
        depth = TimedWait_SuspendSafeWaitHiddenResumeAt_nid_no_patch(depth, interruptedRip, interruptedRsp, rip, rsp);
    }

private:
    int depth;
};

class SingleWaiterCondition {
public:
    SingleWaiterCondition() { TimedWait_SingleWaiterConditionInit_nid_no_patch(&semaphore); }
    ~SingleWaiterCondition() { TimedWait_SingleWaiterConditionDestroy_nid_no_patch(&semaphore); }
    SingleWaiterCondition(const SingleWaiterCondition&) = delete;
    SingleWaiterCondition& operator=(const SingleWaiterCondition&) = delete;

    void NotifyOne() { TimedWait_SingleWaiterConditionNotifyOne_nid_no_patch(&semaphore); }

    template <class TLock, class TPredicate>
    void Wait(TLock& lock, TPredicate predicate) {
        while (!predicate()) {
            lock.unlock();
            waitSignal(nullptr);
            lock.lock();
        }
    }

    template <class TLock, class TPredicate>
    bool WaitUntil(TLock& lock, std::uint64_t deadlineNanos, TPredicate predicate) {
        while (!predicate()) {
            lock.unlock();
            const bool signaled = waitSignal(&deadlineNanos);
            lock.lock();
            if (!signaled) return predicate();
        }
        return true;
    }

private:
    bool waitSignal(const std::uint64_t* deadlineNanos) {
        return TimedWait_SingleWaiterConditionWaitSignal_nid_no_patch(&semaphore, deadlineNanos);
    }

#ifdef __APPLE__
    dispatch_semaphore_t semaphore;
#elif defined(__linux__)
    std::atomic<std::uint32_t> semaphore{0};
#else
    sem_t semaphore;
#endif
};
#endif

}  // namespace TimedWait

#endif
