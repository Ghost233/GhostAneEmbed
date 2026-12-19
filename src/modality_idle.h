#pragma once

// T39b: idle-unload scheduler for EmbeddingGemma 2 media modality towers.
// Pure C++ (no Core ML dependency) so the timing, cancellation, reload and
// media-request/release mutual exclusion contracts are unit-testable. The
// EmbeddingGemma engine supplies the release callback that drops real Core ML
// handles while this controller holds the media operation lock.

#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace ghostane {

class ModalityIdleController {
 public:
  enum class Resource { kVision, kAudio, kMultimodalText };
  using Clock = std::function<std::chrono::steady_clock::time_point()>;
  using ReleaseCallback = std::function<void(const std::vector<Resource> &)>;

  struct Options {
    // Idle window per media activity. Values <= 0 disable automatic release.
    std::chrono::milliseconds timeout{0};
    // When false, callers drive run_due() with an injected clock (unit tests).
    bool background_thread = true;
    // Defaults to std::chrono::steady_clock::now when empty.
    Clock clock;
    // Called with the media operation lock held, for the resources whose idle
    // window expired. Must release their loaded resources; must not call back
    // into the controller.
    ReleaseCallback on_release;
  };

  explicit ModalityIdleController(Options options);
  ~ModalityIdleController();
  ModalityIdleController(const ModalityIdleController &) = delete;
  ModalityIdleController &operator=(const ModalityIdleController &) = delete;

  bool enabled() const { return timeout_.count() > 0; }
  std::chrono::milliseconds timeout() const { return timeout_; }

  // Starts the background timer thread when enabled and configured for one.
  // Idempotent; disabled or manual controllers never spawn a thread.
  void start();
  // Stops and joins the timer thread. Does not fabricate unload state.
  void stop();

  // Reports whether a resource is currently resident. Becoming loaded resets
  // the idle clock; unloaded/absent resources never expire.
  void note_loaded(Resource resource, bool loaded);
  bool is_loaded(Resource resource) const;

  // Resets the idle clock for one resource (media request activity).
  void touch(Resource resource);

  // Acquires the exclusive media operation lock for one media request and
  // refreshes all media idle clocks on entry and completion. The release
  // callback can never overlap a live lease; a request that arrives during a
  // release waits and then observes the released resources (and reloads them).
  class Lease {
   public:
    Lease(Lease &&other) noexcept;
    Lease &operator=(Lease &&other) noexcept = delete;
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    ~Lease();

   private:
    friend class ModalityIdleController;
    Lease(ModalityIdleController *controller, std::unique_lock<std::mutex> lock);
    ModalityIdleController *controller_ = nullptr;
    std::unique_lock<std::mutex> lock_;
  };
  Lease lock_media();

  // Evaluates idle deadlines at the current clock value, invoking on_release
  // and marking expired resources unloaded while holding the media lock.
  // The background thread calls this automatically; manual tests may call it
  // directly when background_thread is false.
  std::vector<Resource> run_due();

 private:
  using TimePoint = std::chrono::steady_clock::time_point;
  static constexpr int kResourceCount = 3;
  static int index_of(Resource resource) { return static_cast<int>(resource); }
  TimePoint now() const;
  void touch_all_locked(TimePoint at);
  std::vector<Resource> due_locked(TimePoint at) const;
  std::optional<TimePoint> next_deadline_locked() const;
  void worker_loop();

  std::chrono::milliseconds timeout_;
  Clock clock_;
  ReleaseCallback on_release_;
  bool background_thread_ = true;

  // Lock order: media_mutex_ before state_mutex_. State-only methods never
  // acquire media_mutex_; the worker releases state_mutex_ before locking
  // media_mutex_ in run_due().
  std::mutex media_mutex_;
  mutable std::mutex state_mutex_;
  std::condition_variable state_cv_;
  bool loaded_[kResourceCount] = {false, false, false};
  TimePoint last_used_[kResourceCount]{};
  bool stop_ = false;
  bool started_ = false;
  std::thread worker_;
};

}  // namespace ghostane
