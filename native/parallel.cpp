#include "parallel.hpp"
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>
namespace {
struct Pool {
  std::mutex use, m; std::condition_variable go, done; std::vector<std::thread> th;
  const std::function<void(int)>* job = nullptr; int parts = 0, left = 0; unsigned long gen = 0; pid_t pid = getpid();
  void grow(int n) { while ((int)th.size() < n) { int id = (int)th.size() + 1; unsigned long g0 = gen; th.emplace_back([this, id, g0] { loop(id, g0); }); th.back().detach(); } }
  void loop(int id, unsigned long seen) {
    for (;;) { std::unique_lock<std::mutex> l(m); go.wait(l, [&] { return gen != seen; }); seen = gen; if (id >= parts) continue; auto* j = job; l.unlock();
      (*j)(id); l.lock(); if (--left == 0) done.notify_one(); } }
  void run(int n, const std::function<void(int)>& f) {
    { std::lock_guard<std::mutex> l(m); grow(n - 1); job = &f; parts = n; left = n - 1; gen++; } go.notify_all(); f(0);
    std::unique_lock<std::mutex> l(m); done.wait(l, [&] { return left == 0; }); }
};
Pool* pool = nullptr; std::mutex make;
thread_local bool inside = false;
}  // namespace
void parallel_for(int n, int threads, const std::function<void(int, int, int)>& f) {
  const int t = std::max(1, std::min(threads, n));
  if (t == 1 || inside) { if (n > 0) f(0, n, 0); return; }  // nested calls run serially
  Pool* p; { std::lock_guard<std::mutex> l(make); if (!pool || pool->pid != getpid()) pool = new Pool(); p = pool; }
  std::unique_lock<std::mutex> l(p->use, std::try_to_lock);
  if (!l.owns_lock()) { for (int i = 0; i < t; i++) f((int)((long)n * i / t), (int)((long)n * (i + 1) / t), i); return; }  // busy: another Python thread
  p->run(t, [&](int i) { inside = true; f((int)((long)n * i / t), (int)((long)n * (i + 1) / t), i); inside = false; });
}
