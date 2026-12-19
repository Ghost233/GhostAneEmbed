#include "modality_idle.h"

#include <utility>

namespace ghostane {

ModalityIdleController::ModalityIdleController(Options options)
    : timeout_(options.timeout),
      clock_(std::move(options.clock)),
      on_release_(std::move(options.on_release)),
      background_thread_(options.background_thread) {
  if (timeout_.count() < 0) timeout_ = std::chrono::milliseconds(0);
  if (!clock_) clock_ = [] { return std::chrono::steady_clock::now(); };
}

ModalityIdleController::~ModalityIdleController() { stop(); }

ModalityIdleController::TimePoint ModalityIdleController::now() const { return clock_(); }

void ModalityIdleController::start() {
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (started_ || !enabled() || !background_thread_) return;
  stop_ = false;
  started_ = true;
  worker_ = std::thread(&ModalityIdleController::worker_loop, this);
}

void ModalityIdleController::stop() {
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    stop_ = true;
  }
  state_cv_.notify_all();
  if (worker_.joinable()) worker_.join();
}

void ModalityIdleController::note_loaded(Resource resource, bool loaded) {
  const int index = index_of(resource);
  if (index < 0 || index >= kResourceCount) return;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    loaded_[index] = loaded;
    if (loaded) last_used_[index] = now();
  }
  state_cv_.notify_all();
}

bool ModalityIdleController::is_loaded(Resource resource) const {
  const int index = index_of(resource);
  if (index < 0 || index >= kResourceCount) return false;
  std::lock_guard<std::mutex> lock(state_mutex_);
  return loaded_[index];
}

void ModalityIdleController::touch(Resource resource) {
  const int index = index_of(resource);
  if (index < 0 || index >= kResourceCount) return;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    last_used_[index] = now();
  }
  state_cv_.notify_all();
}

void ModalityIdleController::touch_all_locked(TimePoint at) {
  for (int i = 0; i < kResourceCount; ++i) last_used_[i] = at;
}

ModalityIdleController::Lease ModalityIdleController::lock_media() {
  std::unique_lock<std::mutex> media_lock(media_mutex_);
  {
    std::lock_guard<std::mutex> state_lock(state_mutex_);
    touch_all_locked(now());
  }
  state_cv_.notify_all();
  return Lease(this, std::move(media_lock));
}

ModalityIdleController::Lease::Lease(ModalityIdleController *controller, std::unique_lock<std::mutex> lock)
    : controller_(controller), lock_(std::move(lock)) {}

ModalityIdleController::Lease::Lease(Lease &&other) noexcept
    : controller_(other.controller_), lock_(std::move(other.lock_)) {
  other.controller_ = nullptr;
}

ModalityIdleController::Lease::~Lease() {
  if (controller_ == nullptr) return;
  {
    std::lock_guard<std::mutex> state_lock(controller_->state_mutex_);
    controller_->touch_all_locked(controller_->now());
  }
  controller_->state_cv_.notify_all();
  controller_ = nullptr;
}

std::vector<ModalityIdleController::Resource> ModalityIdleController::due_locked(TimePoint at) const {
  std::vector<Resource> due;
  if (!enabled()) return due;
  const bool vision_due =
      loaded_[index_of(Resource::kVision)] &&
      (at - last_used_[index_of(Resource::kVision)] >= timeout_);
  const bool audio_due =
      loaded_[index_of(Resource::kAudio)] &&
      (at - last_used_[index_of(Resource::kAudio)] >= timeout_);
  if (vision_due) due.push_back(Resource::kVision);
  if (audio_due) due.push_back(Resource::kAudio);
  // The shared multimodal text bucket is released only once no media tower is
  // still resident or within its own idle window; a busy vision tower keeps
  // the shared bucket alive for a recently active audio request and vice versa.
  const bool tower_remains =
      (loaded_[index_of(Resource::kVision)] && !vision_due) ||
      (loaded_[index_of(Resource::kAudio)] && !audio_due);
  if (loaded_[index_of(Resource::kMultimodalText)] && !tower_remains &&
      (at - last_used_[index_of(Resource::kMultimodalText)] >= timeout_)) {
    due.push_back(Resource::kMultimodalText);
  }
  return due;
}

std::optional<ModalityIdleController::TimePoint> ModalityIdleController::next_deadline_locked() const {
  if (!enabled()) return std::nullopt;
  const bool vision_loaded = loaded_[index_of(Resource::kVision)];
  const bool audio_loaded = loaded_[index_of(Resource::kAudio)];
  bool found = false;
  TimePoint earliest{};
  auto consider = [&](Resource resource) {
    const int index = index_of(resource);
    if (!loaded_[index]) return;
    const TimePoint deadline = last_used_[index] + timeout_;
    if (!found || deadline < earliest) {
      earliest = deadline;
      found = true;
    }
  };
  consider(Resource::kVision);
  consider(Resource::kAudio);
  if (!vision_loaded && !audio_loaded) consider(Resource::kMultimodalText);
  if (!found) return std::nullopt;
  return earliest;
}

void ModalityIdleController::worker_loop() {
  for (;;) {
    {
      std::unique_lock<std::mutex> state_lock(state_mutex_);
      for (;;) {
        if (stop_) return;
        const std::optional<TimePoint> deadline = next_deadline_locked();
        if (!deadline.has_value()) {
          state_cv_.wait(state_lock);
          continue;
        }
        if (now() >= *deadline) break;
        state_cv_.wait_until(state_lock, *deadline);
      }
    }
    run_due();
  }
}

std::vector<ModalityIdleController::Resource> ModalityIdleController::run_due() {
  if (!enabled()) return {};
  std::unique_lock<std::mutex> media_lock(media_mutex_);
  std::vector<Resource> due;
  {
    std::lock_guard<std::mutex> state_lock(state_mutex_);
    due = due_locked(now());
  }
  if (due.empty()) return due;
  if (on_release_) on_release_(due);
  {
    std::lock_guard<std::mutex> state_lock(state_mutex_);
    for (const Resource resource : due) {
      const int index = index_of(resource);
      if (index >= 0 && index < kResourceCount) loaded_[index] = false;
    }
  }
  state_cv_.notify_all();
  return due;
}

}  // namespace ghostane
