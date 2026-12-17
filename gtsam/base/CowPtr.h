/* ----------------------------------------------------------------------------

 * GTSAM Copyright 2010, Georgia Tech Research Corporation,
 * Atlanta, Georgia 30332-0415
 * All Rights Reserved
 * Authors: Frank Dellaert, et al. (see THANKS for the full author list)

 * See LICENSE for the license information

 * -------------------------------------------------------------------------- */

/**
 * @file    CowPtr.h
 * @brief   Thread-safe copy-on-write smart pointer wrapper for structural sharing
 */

#pragma once

#include <atomic>
#include <memory>
#include <utility>

namespace gtsam {

/**
 * Copy-on-write wrapper around std::shared_ptr<T>.
 *
 * Copying a CowPtr is O(1) and shares the underlying object read-only.
 * Calling write() detaches a private copy whenever use_count() > 1, and emits
 * an acquire fence on the unique fast path to synchronize with any prior
 * reader thread releasing its shared_ptr.
 */
template <typename T>
class CowPtr {
  std::shared_ptr<T> ptr_;

 public:
  CowPtr() : ptr_(std::make_shared<T>()) {}
  explicit CowPtr(const T& value) : ptr_(std::make_shared<T>(value)) {}
  explicit CowPtr(T&& value) : ptr_(std::make_shared<T>(std::move(value))) {}

  CowPtr(const CowPtr&) = default;
  CowPtr& operator=(const CowPtr&) = default;
  CowPtr(CowPtr&&) noexcept = default;
  CowPtr& operator=(CowPtr&&) noexcept = default;

  const T& read() const { return *ptr_; }
  const T& operator*() const { return *ptr_; }
  const T* operator->() const { return ptr_.get(); }

  T& write() {
    if (ptr_.use_count() > 1) {
      ptr_ = std::make_shared<T>(*ptr_);
    } else {
      std::atomic_thread_fence(std::memory_order_acquire);
    }
    return *ptr_;
  }

  bool unique() const { return ptr_.use_count() == 1; }
  long use_count() const { return ptr_.use_count(); }

  void reset(const T& value) { ptr_ = std::make_shared<T>(value); }
  void reset(T&& value) { ptr_ = std::make_shared<T>(std::move(value)); }
};

}  // namespace gtsam
